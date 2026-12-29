"""Assistant (d21 "Assistant"): conversations per project, Claude replies with read-only tool calls, proposals and the
user's decisions, auth and audit. The Anthropic client is a fake: no test sends anything over the network."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from modelwright_assistant.service import AssistantService
from modelwright_assistant.tools import Toolbox

from backend.core.features.assistant import AssistantStore, reset_assistant_store
from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.dependencies.assistant import get_assistant_service
from backend.main import app

needs_anthropic = pytest.mark.skipif(find_spec("anthropic") is None, reason="needs the package anthropic")

API = "/api/v1/assistant/conversations"
CONTEXT = {"kind": "pipeline", "pipeline": {"name": "retina", "nodes": [], "edges": []}, "graph_id": None}


def text(value: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=value)


def tool(id_: str, name: str, input_: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=input_)


def answer(*content: SimpleNamespace, stop: str | None = None) -> SimpleNamespace:
    uses = any(b.type == "tool_use" for b in content)
    return SimpleNamespace(stop_reason=stop or ("tool_use" if uses else "end_turn"), content=list(content))


class FakeClaude:
    """Stands in for ``AsyncAnthropic``: answers ``beta.messages.create`` from a script and records every call."""

    def __init__(self, script: list[SimpleNamespace], delay: float = 0.0) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.delay = delay
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    async def _create(self, **params: Any) -> SimpleNamespace:
        self.calls.append({**params, "messages": list(params["messages"])})
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.script.pop(0)


class FakePlatform:
    def __init__(self) -> None:
        self.runs_by_project = {
            "default": [
                {
                    "execution_id": "run-a",
                    "run_number": 3,
                    "pipeline_name": "retina",
                    "status": "failed",
                    "error": "Step Fine-tune failed",
                    "steps": [
                        {
                            "node_id": "ft",
                            "name": "Fine-tune",
                            "type": "finetuning",
                            "status": "failed",
                            "error": "CUDA out of memory",
                            "settings": {"batch_size": 64},
                        },
                    ],
                }
            ]
        }

    async def runs(self, project_id: str, limit: int) -> list[dict[str, Any]]:
        return self.runs_by_project.get(project_id, [])[:limit]

    async def datasets(self, project_id: str) -> list[dict[str, Any]]:
        return [{"id": "ds_1", "name": "fundus", "version": "v1"}] if project_id == "default" else []

    async def dataset_facts(self, project_id: str, dataset_id: str) -> dict[str, Any] | None:
        if project_id != "default" or dataset_id != "ds_1":
            return None
        return {"meta": {"id": "ds_1", "name": "fundus"}, "item_count": 8000, "quality_problems": ["212 greyscale"]}

    async def graph(self, project_id: str, graph_id: str) -> dict[str, Any] | None:
        return None

    async def validate(self, project_id: str, pipeline_json: dict[str, Any]) -> list[str]:
        return []


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(reset_assistant_store())
    url = f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"
    monkeypatch.setattr(settings, "RUN_STORE_URL", url)
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    state: dict[str, Any] = {"key": "sk-test-not-real", "claude": FakeClaude([]), "keys_seen": [], "timeout": 30.0}
    store = AssistantStore(url)
    platform = FakePlatform()

    def factory(api_key: str, timeout: float) -> FakeClaude:
        state["keys_seen"].append(api_key)
        return state["claude"]

    def service() -> AssistantService:
        return AssistantService(store, platform, state["key"], "claude-opus-5-5", state["timeout"], factory)

    app.dependency_overrides[get_assistant_service] = service
    state["client"] = TestClient(app)
    yield state
    app.dependency_overrides.pop(get_assistant_service, None)
    asyncio.run(store.close())
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())


def _start(client: TestClient, headers: dict[str, str] | None = None) -> dict[str, Any]:
    response = client.post(API, json={"context": CONTEXT}, headers=headers or {})
    assert response.status_code == 201, response.text
    return response.json()


def test_conversation_starts_empty_and_is_read_back(setup: dict[str, Any]) -> None:
    client = setup["client"]
    created = _start(client)
    assert created["id"].startswith("ac_") and created["title"] == "retina · new pipeline"
    assert created["context_kind"] == "pipeline" and created["messages"] == []
    assert client.get(f"{API}/{created['id']}").json() == created
    assert client.get(f"{API}/ac_missing").status_code == 404


def test_unconfigured_assistant_answers_503_and_stores_nothing(setup: dict[str, Any]) -> None:
    setup["key"] = ""
    client = setup["client"]
    conv = _start(client)  # starting needs no key
    response = client.post(f"{API}/{conv['id']}/messages", json={"text": "hi", "context": CONTEXT})
    assert response.status_code == 503
    assert "not configured" in response.json()["detail"] and "ANTHROPIC_API_KEY" in response.json()["detail"]
    assert client.get(f"{API}/{conv['id']}").json()["messages"] == []
    assert setup["keys_seen"] == [] and setup["claude"].calls == []


@needs_anthropic
def test_a_reply_runs_read_only_tools_and_carries_a_checked_proposal(setup: dict[str, Any]) -> None:
    client = setup["client"]
    setup["claude"] = FakeClaude(
        [
            answer(
                text("Let me look."),
                tool("t1", "explain_run", {"execution_id": "run-a"}),
                tool("t2", "describe_stage", {"stage_id": "finetuning"}),
            ),
            answer(
                tool(
                    "t3",
                    "propose_steps",
                    {
                        "kind": "fix",
                        "title": "Smaller batches",
                        "steps": [
                            {
                                "id": "ft",
                                "name": "Fine-tune",
                                "type": "finetuning",
                                "config": {"batch_size": 8, "colour": "red"},
                                "depends_on": [],
                                "action": "update",
                            }
                        ],
                        "rationale": "The step ran out of memory.",
                    },
                ),
                tool("t4", "suggest_followups", {"suggestions": ["Run it again", "Show the log"]}),
            ),
            answer(text("The Fine-tune step ran out of GPU memory at batch size 64. Try 8.")),
        ]
    )
    conv = _start(client)
    response = client.post(
        f"{API}/{conv['id']}/messages", json={"text": "Why did run 3 fail?", "context": CONTEXT, "focus_step": "ft"}
    )
    assert response.status_code == 201, response.text
    reply = response.json()
    assert reply["role"] == "assistant" and "ran out of GPU memory" in reply["text"]
    assert reply["suggestions"] == ["Run it again", "Show the log"]
    assert [e["kind"] for e in reply["based_on"]] == ["stage_catalog"]
    assert reply["based_on"][0]["label"].startswith("Stage catalog: ")
    [proposal] = reply["proposals"]
    assert proposal["status"] == "pending" and proposal["kind"] == "fix" and proposal["applied_step_ids"] == []
    assert proposal["steps"][0]["config"] == {"batch_size": 8}  # the unknown key is dropped...
    assert proposal["problems"] == [
        {"step_id": "ft", "message": "Fine-tuning has no setting 'colour'; it was left out", "severity": "warning"}
    ]

    calls = setup["claude"].calls
    assert len(calls) == 3 and setup["keys_seen"] == ["sk-test-not-real"]
    first = calls[0]
    assert first["model"] == "claude-opus-5-5" and first["thinking"] == {"type": "adaptive"}
    assert {t["name"] for t in first["tools"]} >= {"explain_run", "propose_steps", "list_runs"}
    assert "<focus_step>ft</focus_step>" in first["messages"][-1]["content"]
    results = calls[1]["messages"][-1]["content"]  # both tool results in one user message
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"] and not any(r["is_error"] for r in results)
    assert "CUDA out of memory" in results[0]["content"]

    stored = client.get(f"{API}/{conv['id']}").json()["messages"]
    assert [m["role"] for m in stored] == ["user", "assistant"] and stored[0]["text"] == "Why did run 3 fail?"
    assert stored[1] == reply


@needs_anthropic
def test_a_chat_from_any_screen_tells_the_model_which_screen_it_is(setup: dict[str, Any]) -> None:
    client = setup["client"]
    context = {"kind": "page", "page": {"path": "/runs/run-a/failure", "title": "Failed run"}}
    conv = client.post(API, json={"context": context}).json()
    assert conv["context_kind"] == "page" and conv["title"] == "Workspace chat"
    setup["claude"] = FakeClaude(
        [answer(tool("t1", "describe_screen", {"screen": "Runs"})), answer(text("Under Runs."))]
    )
    reply = client.post(f"{API}/{conv['id']}/messages", json={"text": "Where are my runs?", "context": context})
    assert reply.status_code == 201 and reply.json()["text"] == "Under Runs."
    asked, answered = setup["claude"].calls
    assert asked["messages"][-1]["content"].startswith(
        '<page>{"path": "/runs/run-a/failure", "title": "Failed run"}</page>'
    )
    assert "- Automations (Build): " in asked["system"] and "- Runs (" in asked["system"]
    assert "every run of the project" in answered["messages"][-1]["content"][0]["content"].lower()
    too_long = {"kind": "page", "page": {"path": "/" * 1001, "title": ""}}
    assert client.post(API, json={"context": too_long}).status_code == 422


def test_a_screen_is_explained_step_by_step_and_an_unknown_one_is_an_error() -> None:
    toolbox = Toolbox(FakePlatform(), "default", {"kind": "page"})
    runs, failed = asyncio.run(toolbox.run("describe_screen", {"screen": "runs"}))
    assert not failed and "pause, resume or stop" in runs
    message, failed = asyncio.run(toolbox.run("describe_screen", {"screen": "nowhere"}))
    assert failed and "Automations" in message


def test_a_draft_with_an_unknown_stage_goes_back_to_the_model_with_the_valid_ones() -> None:
    toolbox = Toolbox(FakePlatform(), "default", {"kind": "page"})
    step = {"id": "s", "name": "Tune", "type": "fine-tune", "config": {}, "depends_on": [], "action": "add"}
    draft = {"kind": "draft_pipeline", "title": "Text", "steps": [step]}
    message, failed = asyncio.run(toolbox.run("propose_steps", draft))
    assert failed and "fine-tune" in message and "finetuning" in message and toolbox.proposals == []
    draft["steps"] = [{**step, "type": "finetuning"}]
    _, failed = asyncio.run(toolbox.run("propose_steps", draft))
    assert not failed and len(toolbox.proposals) == 1


@needs_anthropic
def test_decisions_are_recorded_and_told_to_the_next_reply(setup: dict[str, Any]) -> None:
    client = setup["client"]
    step = {"id": "s1", "name": "Clean", "type": "preprocessing", "config": {}, "depends_on": [], "action": "add"}
    step2 = {**step, "id": "s2", "name": "Tokenize", "type": "tokenization", "depends_on": ["s1"]}
    setup["claude"] = FakeClaude(
        [
            answer(tool("t1", "propose_steps", {"kind": "draft_pipeline", "title": "Text", "steps": [step, step2]})),
            answer(text("Here is a draft.")),
            answer(text("Noted.")),
        ]
    )
    conv = _start(client)
    reply = client.post(f"{API}/{conv['id']}/messages", json={"text": "Build it", "context": CONTEXT}).json()
    proposal = reply["proposals"][0]
    assert proposal["problems"] == []
    url = f"{API}/{conv['id']}/proposals/{proposal['id']}"
    saved = client.patch(url, json={"status": "partially_applied", "applied_step_ids": ["s1", "s1"]}).json()
    assert saved["status"] == "partially_applied" and saved["applied_step_ids"] == ["s1"]
    assert client.get(f"{API}/{conv['id']}").json()["messages"][1]["proposals"][0] == saved
    assert client.patch(f"{API}/{conv['id']}/proposals/ap_missing", json={"status": "applied"}).status_code == 404
    assert client.patch(url, json={"status": "pending"}).status_code == 422  # only decisions are recorded

    client.post(f"{API}/{conv['id']}/messages", json={"text": "Next?", "context": CONTEXT})
    history = setup["claude"].calls[-1]["messages"]
    assert history[0] == {"role": "user", "content": "Build it"}
    assert "status partially_applied; accepted: s1" in history[1]["content"]


@needs_anthropic
def test_conversations_and_runs_are_scoped_to_the_project(setup: dict[str, Any]) -> None:
    client = setup["client"]
    other = {"X-Project-Id": client.post("/api/v1/projects", json={"name": "Other"}).json()["id"]}
    mine = _start(client)
    assert client.get(f"{API}/{mine['id']}", headers=other).status_code == 404
    body = {"text": "hi", "context": CONTEXT}
    assert client.post(f"{API}/{mine['id']}/messages", json=body, headers=other).status_code == 404
    assert (
        client.patch(f"{API}/{mine['id']}/proposals/ap_x", json={"status": "applied"}, headers=other).status_code == 404
    )

    setup["claude"] = FakeClaude(
        [
            answer(tool("t1", "explain_run", {"execution_id": "run-a"}), tool("t2", "list_datasets", {})),
            answer(text("No such run here.")),
        ]
    )
    theirs = _start(client, other)
    assert client.post(f"{API}/{theirs['id']}/messages", json=body, headers=other).status_code == 201
    results = setup["claude"].calls[1]["messages"][-1]["content"]
    assert results[0]["is_error"] and "No run 'run-a' in this project" in results[0]["content"]
    assert results[1]["content"] == "[]"  # the default project's dataset is not listed


def test_writes_need_the_write_role_and_are_audited(setup: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    client = setup["client"]
    admin_token = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(admin_token))
    admin = {"Authorization": f"Bearer {admin_token}"}
    viewer = client.post("/api/v1/auth/users", json={"name": "Vic", "role": "viewer"}, headers=admin).json()
    token = client.post("/api/v1/auth/tokens", json={"name": "t", "user_id": viewer["id"]}, headers=admin).json()
    as_viewer = {"Authorization": f"Bearer {token['token']}"}

    assert client.post(API, json={"context": CONTEXT}).status_code == 401
    assert client.post(API, json={"context": CONTEXT}, headers=as_viewer).status_code == 403
    conv = _start(client, admin)
    assert client.get(f"{API}/{conv['id']}", headers=as_viewer).status_code == 200  # reading is allowed
    body = {"text": "hi", "context": CONTEXT}
    assert client.post(f"{API}/{conv['id']}/messages", json=body, headers=as_viewer).status_code == 403

    events = client.get("/api/v1/audit/events", headers=admin).json()["items"]
    started = [e for e in events if e["action"] == "assistant_conversation_started"]
    assert [(e["outcome"], e["resource_id"]) for e in started] == [("success", conv["id"]), ("denied", "")]


@needs_anthropic
def test_a_slow_reply_times_out_with_502(setup: dict[str, Any]) -> None:
    client = setup["client"]
    setup["timeout"] = 0.05
    setup["claude"] = FakeClaude([answer(text("late"))], delay=1.0)
    conv = _start(client)
    response = client.post(f"{API}/{conv['id']}/messages", json={"text": "hi", "context": CONTEXT})
    assert response.status_code == 502 and "longer than" in response.json()["detail"]
    assert client.get(f"{API}/{conv['id']}").json()["messages"] == []


def test_proposal_checks_follow_the_stage_catalog() -> None:
    toolbox = Toolbox(FakePlatform(), "default", {"pipeline": {"nodes": [{"id": "existing"}]}})
    _, is_error = asyncio.run(
        toolbox.run(
            "propose_steps",
            {
                "kind": "add_steps",
                "title": "x",
                "steps": [
                    {
                        "id": "b",
                        "name": "B",
                        "type": "preprocessing",
                        "config": {"clean_method": "magic"},
                        "depends_on": ["existing", "ghost"],
                        "action": "add",
                    },
                ],
            },
        )
    )
    assert not is_error
    problems = toolbox.proposals[0]["problems"]
    assert any(p["step_id"] == "b" and "magic" in p["message"] and p["severity"] == "error" for p in problems)
    assert any(p["step_id"] == "b" and "ghost" in p["message"] and p["severity"] == "warning" for p in problems)
    assert not any("existing" in p["message"] for p in problems)
    assert asyncio.run(toolbox.run("no_tool", {}))[1] is True
    assert asyncio.run(toolbox.run("describe_stage", {}))[1] is True  # invalid input is an error result


def test_the_key_setting_is_never_shown() -> None:
    cfg = settings.model_copy(update={"ANTHROPIC_API_KEY": type(settings.ANTHROPIC_API_KEY)("sk-ant-hidden")})
    assert "sk-ant-hidden" not in repr(cfg) and "sk-ant-hidden" not in str(cfg.model_dump())
