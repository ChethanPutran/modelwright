"""Assistant streaming (ISS-0216): text deltas and tool progress as server-sent events, for Claude (fake SDK stream)
and for an OpenAI-compatible server (httpx mock transport). The final message is stored only when the reply completes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from contextlib import asynccontextmanager
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from modelwright_assistant import llm
from modelwright_assistant.service import AssistantService
from modelwright_assistant.tools import Toolbox

from backend.core.features.assistant import AssistantStore, reset_assistant_store
from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import store as identity
from backend.dependencies.assistant import get_assistant_service
from backend.main import app

needs_anthropic = pytest.mark.skipif(find_spec("anthropic") is None, reason="needs the package anthropic")

API = "/api/v1/assistant/conversations"
CONTEXT = {"kind": "pipeline", "pipeline": {"name": "retina", "nodes": [], "edges": []}, "graph_id": None}


class FakePlatform:
    async def runs(self, project_id: str, limit: int) -> list[dict[str, Any]]:
        return []

    async def datasets(self, project_id: str) -> list[dict[str, Any]]:
        return []

    async def dataset_facts(self, project_id: str, dataset_id: str) -> dict[str, Any] | None:
        return None

    async def graph(self, project_id: str, graph_id: str) -> dict[str, Any] | None:
        return None

    async def validate(self, project_id: str, pipeline_json: dict[str, Any]) -> list[str]:
        return []


def _text(value: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=value)


class FakeClaudeStream:
    """``client.beta.messages.stream(...)``: yields the scripted text pieces, then the final message."""

    def __init__(self, script: list[tuple[list[str], SimpleNamespace]]) -> None:
        self.script = list(script)
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    @asynccontextmanager
    async def _stream(self, **params: Any) -> Any:
        pieces, final = self.script.pop(0)

        async def text_stream() -> Any:
            for piece in pieces:
                yield piece

        async def get_final_message() -> SimpleNamespace:
            return final

        yield SimpleNamespace(text_stream=text_stream(), get_final_message=get_final_message)


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(reset_assistant_store())
    url = f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"
    monkeypatch.setattr(settings, "RUN_STORE_URL", url)
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    state: dict[str, Any] = {"key": "sk-test-not-real", "client": FakeClaudeStream([])}
    store = AssistantStore(url)
    app.dependency_overrides[get_assistant_service] = lambda: AssistantService(
        store, FakePlatform(), state["key"], "claude-opus-5-5", 30.0, lambda key, timeout: state["client"]
    )
    state["http"] = TestClient(app)
    yield state
    app.dependency_overrides.pop(get_assistant_service, None)
    asyncio.run(store.close())
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())


def _events(body: str) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for block in body.strip().split("\n\n"):
        lines = block.split("\n")
        out.append((lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: "))))
    return out


def _start(http: TestClient) -> str:
    return str(http.post(API, json={"context": CONTEXT}).json()["id"])


@needs_anthropic
def test_claude_reply_streams_text_then_the_stored_message(setup: dict[str, Any]) -> None:
    setup["client"] = FakeClaudeStream(
        [
            (
                ["Your run ", "failed: ", "out of memory."],
                SimpleNamespace(stop_reason="end_turn", content=[_text("Your run failed: out of memory.")]),
            )
        ]
    )
    http: TestClient = setup["http"]
    conversation = _start(http)
    response = http.post(f"{API}/{conversation}/messages/stream", json={"text": "Why?", "context": CONTEXT})
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
    events = _events(response.text)
    assert [k for k, _ in events] == ["text", "text", "text", "message"]
    assert "".join(p["text"] for k, p in events if k == "text") == "Your run failed: out of memory."
    assert events[-1][1]["text"] == "Your run failed: out of memory." and events[-1][1]["role"] == "assistant"
    stored = http.get(f"{API}/{conversation}").json()["messages"]
    assert [m["role"] for m in stored] == ["user", "assistant"]


@needs_anthropic
def test_tool_rounds_are_announced(setup: dict[str, Any]) -> None:
    use = SimpleNamespace(type="tool_use", id="t1", name="suggest_followups", input={"suggestions": ["Why?"]})
    setup["client"] = FakeClaudeStream(
        [
            (["Looking. "], SimpleNamespace(stop_reason="tool_use", content=[_text("Looking. "), use])),
            (["Done."], SimpleNamespace(stop_reason="end_turn", content=[_text("Done.")])),
        ]
    )
    http: TestClient = setup["http"]
    conversation = _start(http)
    response = http.post(f"{API}/{conversation}/messages/stream", json={"text": "Hi", "context": CONTEXT})
    kinds = [(k, p.get("name")) for k, p in _events(response.text)]
    assert ("tool", "suggest_followups") in kinds and kinds[-1][0] == "message"


def test_not_configured_and_unknown_conversation_answer_before_the_stream_opens(setup: dict[str, Any]) -> None:
    http: TestClient = setup["http"]
    conversation = _start(http)
    assert http.post(f"{API}/ac_missing/messages/stream", json={"text": "x", "context": CONTEXT}).status_code == 404
    setup["key"] = ""
    response = http.post(f"{API}/{conversation}/messages/stream", json={"text": "x", "context": CONTEXT})
    assert response.status_code == 503


@needs_anthropic
def test_a_failing_model_ends_the_stream_with_an_error_event_and_stores_nothing(setup: dict[str, Any]) -> None:
    class Broken:
        beta = SimpleNamespace(
            messages=SimpleNamespace(stream=lambda **_: (_ for _ in ()).throw(llm.AssistantUnavailableError("down")))
        )

    setup["client"] = Broken()
    http: TestClient = setup["http"]
    conversation = _start(http)
    events = _events(http.post(f"{API}/{conversation}/messages/stream", json={"text": "x", "context": CONTEXT}).text)
    assert events == [("error", {"status": 502, "detail": "down"})]
    assert http.get(f"{API}/{conversation}").json()["messages"] == []


# --- the OpenAI-compatible server ---------------------------------------------------------------------------------


def _sse(*chunks: dict[str, Any]) -> bytes:
    return ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()


def _chunk(content: str | None = None, finish: str | None = None, tool: dict[str, Any] | None = None) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    if content is not None:
        delta["content"] = content
    if tool is not None:
        delta["tool_calls"] = [tool]
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


def test_openai_stream_assembles_text_tool_calls_and_hides_thinking() -> None:
    bodies = [
        _sse(
            _chunk("<thi"),
            _chunk("nk>plan</think>Check"),
            _chunk(
                "ing. ",
                None,
                {"index": 0, "id": "c1", "function": {"name": "suggest_followups", "arguments": '{"sugge'}},
            ),
            _chunk(None, "tool_calls", {"index": 0, "function": {"arguments": 'stions": ["Why?"]}'}}),
        ),
        _sse(_chunk("All "), _chunk("good.", "stop")),
    ]
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, content=bodies.pop(0), headers={"content-type": "text/event-stream"})

    client = llm.OpenAICompatClient("http://llm.test/v1", "", 5.0, transport=httpx.MockTransport(handler))
    toolbox = Toolbox(FakePlatform(), "default", CONTEXT)
    emitted: list[tuple[str, dict[str, Any]]] = []

    async def emit(kind: str, payload: dict[str, Any]) -> None:
        emitted.append((kind, payload))

    answer = asyncio.run(llm.reply_openai(client, "m", [{"role": "user", "content": "hi"}], toolbox, emit))
    assert answer == "All good." and all(call["stream"] for call in seen)
    assert "".join(p["text"] for k, p in emitted if k == "text") == "Checking. All good."
    assert ("tool", {"name": "suggest_followups"}) in emitted
    assert toolbox.suggestions == ["Why?"]


def test_think_filter_handles_tags_split_across_chunks() -> None:
    think = llm._ThinkFilter()
    out = "".join(think.feed(c) for c in ["a<", "think>hid", "den</thi", "nk>b", " <not a tag"]) + think.flush()
    assert out == "ab <not a tag"
