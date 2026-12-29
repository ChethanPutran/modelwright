"""The assistant answered by a local OpenAI-compatible server (vLLM): the tool loop, the client's errors, the service's
provider switch and the shared client. No test reaches a network: the server is a fake or an ``httpx.MockTransport``."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from modelwright_assistant import llm
from modelwright_assistant.llm import OpenAICompatClient
from modelwright_assistant.service import AssistantService
from modelwright_assistant.tools import Toolbox

from backend.core.features.assistant import AssistantNotConfiguredError, AssistantStore, AssistantUnavailableError
from backend.core.platform.config import settings
from backend.dependencies import assistant as dependency

BASE = "http://vllm.local:8001/v1"


def completion(content: str | None = None, calls: list[dict[str, Any]] | None = None, finish: str = "stop") -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
        finish = "tool_calls"
    return {"choices": [{"index": 0, "message": message, "finish_reason": finish}]}


def call(id_: str, name: str, arguments: Any) -> dict[str, Any]:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": raw}}


class FakeLocal:
    """Stands in for ``OpenAICompatClient``: answers ``chat`` from a script and records every request."""

    def __init__(self, script: list[dict[str, Any]], followups: list[str] | None = None) -> None:
        self.script = list(script)
        self.followups = ["Which stage next?"] if followups is None else followups
        self.requests: list[dict[str, Any]] = []

    @property
    def main_requests(self) -> list[dict[str, Any]]:
        """The requests of the reply itself, without the extra one that asks for follow-up suggestions."""
        return [r for r in self.requests if not isinstance(r["tool_choice"], dict)]

    async def chat(self, params: dict[str, Any]) -> dict[str, Any]:
        self.requests.append({**params, "messages": [dict(m) for m in params["messages"]]})
        if isinstance(params["tool_choice"], dict):  # the forced suggest_followups call
            return completion(None, [call("f1", "suggest_followups", {"suggestions": self.followups})])
        return self.script.pop(0)


class FakePlatform:
    async def runs(self, project_id: str, limit: int) -> list[dict[str, Any]]:
        return []

    async def datasets(self, project_id: str) -> list[dict[str, Any]]:
        return [{"id": "ds_1", "name": "fundus", "version": "v1"}]

    async def dataset_facts(self, project_id: str, dataset_id: str) -> dict[str, Any] | None:
        return None

    async def graph(self, project_id: str, graph_id: str) -> dict[str, Any] | None:
        return None

    async def validate(self, project_id: str, pipeline_json: dict[str, Any]) -> list[str]:
        return []


def _toolbox() -> Toolbox:
    return Toolbox(FakePlatform(), "default", {"kind": "pipeline", "pipeline": {"name": "p", "nodes": [], "edges": []}})


def _ask(client: Any, text: str = "which datasets do I have?") -> tuple[str, list[dict[str, Any]]]:
    messages = [{"role": "user", "content": text}]
    return asyncio.run(llm.reply_openai(client, "qwen", messages, _toolbox())), messages


# --- the loop -----------------------------------------------------------------------------------------------------


def test_a_plain_answer_sends_the_system_prompt_and_the_tools_in_the_chat_format() -> None:
    client = FakeLocal([completion("You have none yet.")])
    answer, _ = _ask(client)
    assert answer == "You have none yet."
    request = client.requests[0]
    assert request["model"] == "qwen" and request["tool_choice"] == "auto"
    assert request["max_tokens"] == llm.LOCAL_MAX_TOKENS
    assert request["messages"][0] == {"role": "system", "content": llm.SYSTEM_PROMPT + llm.LOCAL_PROMPT_ADDENDUM}
    assert request["messages"][1] == {"role": "user", "content": "which datasets do I have?"}
    names = {t["function"]["name"] for t in request["tools"]}
    assert {"list_datasets", "propose_steps"} <= names
    assert all(t["type"] == "function" and t["function"]["parameters"]["type"] == "object" for t in request["tools"])


def test_a_tool_call_runs_the_tool_and_its_result_goes_back_as_a_tool_message() -> None:
    client = FakeLocal(
        [completion(None, [call("c1", "list_datasets", {})]), completion("You have the fundus dataset.")]
    )
    answer, _ = _ask(client)
    assert answer == "You have the fundus dataset."
    second = client.main_requests[1]["messages"]
    assert second[-2]["role"] == "assistant" and second[-2]["tool_calls"][0]["id"] == "c1"
    assert second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "c1"
    assert "fundus" in second[-1]["content"] and not second[-1]["content"].startswith("Error:")


def test_a_tool_error_is_marked_for_the_model_and_the_loop_goes_on() -> None:
    client = FakeLocal([completion(None, [call("c1", "describe_stage", {})]), completion("Which stage?")])
    answer, _ = _ask(client)
    result = client.requests[1]["messages"][-1]["content"]
    assert answer == "Which stage?" and result.startswith("Error: Invalid input for describe_stage")


def test_arguments_that_are_not_json_become_an_invalid_input_error_not_a_crash() -> None:
    client = FakeLocal([completion(None, [call("c1", "describe_stage", "{not json")]), completion("Sorry.")])
    answer, _ = _ask(client)
    assert answer == "Sorry." and client.requests[1]["messages"][-1]["content"].startswith("Error:")


def test_an_unknown_tool_name_is_reported_to_the_model() -> None:
    client = FakeLocal([completion(None, [call("c1", "delete_everything", {})]), completion("I cannot.")])
    _ask(client)
    assert "Unknown tool 'delete_everything'" in client.requests[1]["messages"][-1]["content"]


def test_reasoning_blocks_are_removed_from_the_answer() -> None:
    answer, _ = _ask(FakeLocal([completion("<think>the user wants datasets\nlist them</think>\n\nOne dataset.")]))
    assert answer == "One dataset."


def test_a_cut_off_answer_says_so_and_an_empty_one_is_replaced() -> None:
    assert _ask(FakeLocal([completion("Partial", finish="length")]))[0].endswith("(The answer was cut off.)")
    assert _ask(FakeLocal([completion("")]))[0] == "I have nothing to add."


def test_a_content_filter_stop_gives_the_refusal_text() -> None:
    assert _ask(FakeLocal([completion("", finish="content_filter")]))[0] == llm.REFUSAL_TEXT


def test_a_model_that_never_stops_calling_tools_ends_after_the_round_limit() -> None:
    script = [completion(None, [call(f"c{i}", "list_datasets", {})]) for i in range(llm.MAX_TOOL_ROUNDS)]
    assert _ask(FakeLocal(script))[0] == llm.ROUNDS_TEXT


def test_an_answer_without_choices_is_unavailable_not_a_crash() -> None:
    with pytest.raises(AssistantUnavailableError, match="unexpected format"):
        _ask(FakeLocal([{"object": "error"}]))


# --- follow-up suggestions (the chips under an answer) -----------------------------------------------------------------


def _ask_with(client: FakeLocal) -> tuple[str, Toolbox]:
    toolbox = _toolbox()
    messages = [{"role": "user", "content": "why did it fail?"}]
    return asyncio.run(llm.reply_openai(client, "qwen", messages, toolbox)), toolbox


def test_the_system_prompt_for_a_local_model_tells_it_to_use_the_tool_for_follow_ups() -> None:
    client = FakeLocal([completion("It ran out of memory.")])
    _ask_with(client)
    system = client.requests[0]["messages"][0]["content"]
    assert system.startswith(llm.SYSTEM_PROMPT) and "Never write follow-up suggestions" in system


def test_an_answer_without_suggestions_gets_them_from_one_forced_tool_call() -> None:
    client = FakeLocal([completion("It ran out of memory.")], followups=["Lower the batch size?", "Show the run"])
    answer, toolbox = _ask_with(client)
    assert answer == "It ran out of memory." and toolbox.suggestions == ["Lower the batch size?", "Show the run"]
    extra = client.requests[-1]
    assert extra["tool_choice"] == {"type": "function", "function": {"name": "suggest_followups"}}
    assert [t["function"]["name"] for t in extra["tools"]] == ["suggest_followups"]
    assert extra["messages"][-2] == {"role": "assistant", "content": "It ran out of memory."}
    assert extra["messages"][-1] == {"role": "user", "content": llm.FOLLOWUPS_REQUEST}
    assert extra["max_tokens"] == llm.FOLLOWUPS_MAX_TOKENS


def test_no_extra_call_when_the_model_already_suggested_follow_ups() -> None:
    client = FakeLocal(
        [
            completion(None, [call("c1", "suggest_followups", {"suggestions": ["Next?"]})]),
            completion("Done."),
        ]
    )
    _, toolbox = _ask_with(client)
    assert toolbox.suggestions == ["Next?"] and len(client.requests) == 2
    assert all(not isinstance(r["tool_choice"], dict) for r in client.requests)


def test_a_cut_off_or_empty_answer_does_not_ask_for_suggestions() -> None:
    cut = FakeLocal([completion("Partial", finish="length")])
    _ask_with(cut)
    assert len(cut.requests) == 1
    empty = FakeLocal([completion("")])
    _ask_with(empty)
    assert len(empty.requests) == 1


def test_a_failed_suggestion_call_does_not_fail_the_reply() -> None:
    class Failing(FakeLocal):
        async def chat(self, params: dict[str, Any]) -> dict[str, Any]:
            if isinstance(params["tool_choice"], dict):
                raise AssistantUnavailableError("The local model server answered with an error (500)")
            return await super().chat(params)

    answer, toolbox = _ask_with(Failing([completion("It ran out of memory.")]))
    assert answer == "It ran out of memory." and toolbox.suggestions == []


def test_a_model_that_answers_the_forced_call_with_text_leaves_the_chips_empty() -> None:
    class Rambling(FakeLocal):
        async def chat(self, params: dict[str, Any]) -> dict[str, Any]:
            if isinstance(params["tool_choice"], dict):
                return completion("Sure! Here are some ideas.")
            return await super().chat(params)

    answer, toolbox = _ask_with(Rambling([completion("It ran out of memory.")]))
    assert answer == "It ran out of memory." and toolbox.suggestions == []


# --- the client -----------------------------------------------------------------------------------------------------


def _client(handler: Any, key: str = "") -> OpenAICompatClient:
    return OpenAICompatClient(BASE + "/", key, 5.0, transport=httpx.MockTransport(handler))


def test_the_client_posts_to_chat_completions_with_the_key_only_when_there_is_one() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=completion("hi"))

    assert asyncio.run(_client(handler, "secret-key").chat({"model": "m", "messages": []}))["choices"]
    assert asyncio.run(_client(handler).chat({"model": "m", "messages": []}))["choices"]
    assert str(seen[0].url) == f"{BASE}/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer secret-key" and "authorization" not in seen[1].headers
    assert json.loads(seen[0].content) == {"model": "m", "messages": []}


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (401, {"error": {"message": "bad key"}}, "rejected the key (check ASSISTANT_API_KEY)"),
        (404, {"error": {"message": "The model `x` does not exist."}}, "has no model 'qwen'"),
        (429, {}, "is busy"),
        (400, {"error": {"message": "auto tool choice requires --enable-auto-tool-choice"}}, "--tool-call-parser"),
        (500, {"error": {"message": "CUDA out of memory"}}, "(500): CUDA out of memory"),
    ],
)
def test_server_errors_become_readable_messages(status: int, body: dict[str, Any], expected: str) -> None:
    client = _client(lambda request: httpx.Response(status, json=body))
    with pytest.raises(AssistantUnavailableError, match=expected.replace("(", r"\(").replace(")", r"\)")) as raised:
        asyncio.run(client.chat({"model": "qwen", "messages": []}))
    assert "secret-key" not in str(raised.value)


def test_an_unreachable_server_and_a_timeout_are_readable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    with pytest.raises(AssistantUnavailableError, match=r"could not be reached \(check ASSISTANT_BASE_URL\)"):
        asyncio.run(_client(refuse).chat({"model": "m", "messages": []}))
    with pytest.raises(AssistantUnavailableError, match="did not answer in time"):
        asyncio.run(_client(slow).chat({"model": "m", "messages": []}))


def test_a_connection_that_times_out_is_not_reported_as_a_slow_answer() -> None:
    """A firewall or another Docker network drops the connection: that is "could not be reached", not "too slow"."""

    def dropped(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("no answer to the connection")

    with pytest.raises(AssistantUnavailableError, match="connection timed out") as raised:
        asyncio.run(_client(dropped).chat({"model": "m", "messages": []}))
    assert "could not be reached" in str(raised.value) and "ASSISTANT_BASE_URL" in str(raised.value)
    assert "did not answer in time" not in str(raised.value)


def test_an_answer_that_is_not_json_is_unavailable() -> None:
    client = _client(lambda request: httpx.Response(200, text="<html>proxy</html>"))
    with pytest.raises(AssistantUnavailableError, match="did not answer with JSON"):
        asyncio.run(client.chat({"model": "m", "messages": []}))


# --- the service and the dependency -----------------------------------------------------------------------------------


def _service(tmp_path: Path, **kwargs: Any) -> AssistantService:
    store = AssistantStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    defaults: dict[str, Any] = {"provider": "openai", "base_url": BASE}
    return AssistantService(store, FakePlatform(), "", "qwen", 30.0, **{**defaults, **kwargs})  # type: ignore[arg-type]


def test_a_local_model_needs_a_url_not_a_key(tmp_path: Path) -> None:
    assert _service(tmp_path).configured
    assert not _service(tmp_path, base_url="").configured
    claude = AssistantService(AssistantStore("sqlite+aiosqlite://"), FakePlatform(), "", "m", 30.0)  # type: ignore[arg-type]
    assert not claude.configured  # Claude without a key is still off


def test_an_unconfigured_local_model_names_the_setting_to_set(tmp_path: Path) -> None:
    service = _service(tmp_path, base_url="")
    with pytest.raises(AssistantNotConfiguredError, match="ASSISTANT_BASE_URL"):
        asyncio.run(service.send("default", "conv", "hi", {"kind": "pipeline"}, None))


def test_a_message_is_answered_by_the_local_model_and_stored(tmp_path: Path) -> None:
    local = FakeLocal([completion(None, [call("c1", "list_datasets", {})]), completion("You have fundus.")])
    service = _service(tmp_path, client_factory=lambda key, timeout: local)
    context = {"kind": "pipeline", "pipeline": {"name": "p", "nodes": [], "edges": []}, "graph_id": None}

    async def run() -> tuple[dict[str, Any], dict[str, Any]]:
        conversation = await service.start("default", context, None)
        reply = await service.send("default", conversation["id"], "what data?", context, None)
        return reply, await service.get("default", conversation["id"])

    reply, stored = asyncio.run(run())
    assert reply["text"] == "You have fundus." and reply["role"] == "assistant"
    assert [m["role"] for m in stored["messages"]] == ["user", "assistant"]
    assert stored["messages"][0]["text"] == "what data?"  # the canvas wrapper is not stored
    assert len(local.main_requests) == 2 and len(local.requests) == 3  # two rounds, then the follow-ups
    assert stored["messages"][1]["suggestions"] == ["Which stage next?"]


def test_the_dependency_builds_a_local_service_from_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ASSISTANT_PROVIDER", "openai")
    monkeypatch.setattr(settings, "ASSISTANT_BASE_URL", f" {BASE} ")
    monkeypatch.setattr(settings, "ASSISTANT_MODEL", "qwen")
    service = dependency.get_assistant_service()
    assert service.local and service.configured and service.base_url == BASE and service.model == "qwen"
    first = service._client_factory("", 30.0)
    assert service._client_factory("", 30.0) is first  # one client per URL, key and timeout, not one per request
    assert isinstance(first, OpenAICompatClient) and first.base_url == BASE


def test_the_default_provider_is_still_claude(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ASSISTANT_PROVIDER", "anthropic")
    monkeypatch.setattr(settings, "ASSISTANT_BASE_URL", BASE)  # ignored for Claude
    assert not dependency.get_assistant_service().local


def test_running_out_of_rounds_with_a_draft_attached_presents_the_draft() -> None:
    step = {"id": "s", "name": "Clean", "type": "preprocessing", "config": {}, "depends_on": [], "action": "add"}
    draft = call("c0", "propose_steps", {"kind": "draft_pipeline", "title": "Text", "steps": [step]})
    lookups = [completion(None, [call(f"c{i}", "list_stages", {})]) for i in range(1, llm.MAX_TOOL_ROUNDS)]
    answer, _ = _ask(FakeLocal([completion(None, [draft]), *lookups]))
    assert answer == llm.DRAFT_TEXT
