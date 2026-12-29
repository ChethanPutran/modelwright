"""The plugin's kinds through the /data-generators routes: previews, runs, estimates and reports, and what the platform
says without the plugin."""

from __future__ import annotations

import json
import multiprocessing
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from api.test_data_generators import API, _create, _kind, env  # noqa: F401 (env is a fixture)
from first_party_plugins import without_plugin_entries
from modelwright_datagen import diffusion, fitted_table, llm_text, speech

from backend.core.engines.data_generation import GENERATOR_KINDS, GeneratorError, default_document, parse
from backend.core.features.data_generators import service as generator_service
from backend.core.features.data_pipelines import preview_worker
from backend.core.platform.config import settings
from backend.core.platform.first_party import FIRST_PARTY

from .test_speech import fake_model

HINT = "install or enable the Data generation plugin on the Plugins screen"
MOVED = {k.id: k.name for m in (fitted_table, diffusion, speech, llm_text) for k in m.KINDS}


def in_process(job: Any, hard_limit_seconds: float | None = None) -> dict[str, Any]:
    """The preview child's work in this process, so the fake model below applies (a spawned child would not
    see it)."""
    receiver, sender = multiprocessing.Pipe(duplex=False)
    preview_worker._child(sender, job)
    outcome = receiver.recv()
    assert outcome[0] == "ok", outcome
    result: dict[str, Any] = outcome[1]
    return result


@pytest.fixture(autouse=True)
def previews_in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generator_service, "run_preview", in_process)


def test_what_moved_is_listed_with_its_form(env: Any) -> None:
    assert next(p for p in FIRST_PARTY if p.name == "datagen").provides == {"generator": MOVED}
    kinds = {k["id"]: k for k in env[0].get(f"{API}/kinds").json()}
    assert all(kinds[k]["available"] and kinds[k]["default_document"] for k in MOVED)
    assert kinds["tabular.fitted"]["fits_model"] and not kinds["tabular.fitted"]["calls_model"]
    assert kinds["text.llm"]["calls_model"] and kinds["text.llm"]["warning"]


def test_without_the_plugin_the_kinds_name_it(env: Any) -> None:
    client, _ = env
    document = default_document(GENERATOR_KINDS["text.llm"])
    saved = _create(client, "text.llm", name="support")
    with without_plugin_entries("generator"):
        kinds = {k["id"]: k for k in client.get(f"{API}/kinds").json()}
        assert all(not kinds[k]["available"] and kinds[k]["disabled_note"] == HINT for k in MOVED)
        assert {kinds[k]["modality"] for k in MOVED} == {"tabular", "image", "audio", "text"}
        assert kinds["text.template"]["available"]
        with pytest.raises(GeneratorError, match=HINT):
            parse(document)
        assert client.get(f"{API}/{saved['id']}").status_code == 200  # a saved generator still opens
        refused = client.post(f"{API}/{saved['id']}/runs", json={"rows": 5, "dataset_name": "x"})
        assert refused.status_code == 400 and HINT in refused.text


def test_a_speech_generator_previews_clips_and_writes_audio_datasets(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    client, controller = env
    monkeypatch.setattr(speech, "load_speech_model", lambda model, vocoder, voices=None: fake_model())
    created = _create(client, "audio.speech", name="commands", voices=["slt", "ksp"])
    preview = client.post(f"{API}/{created['id']}/previews", json={"rows": 4}).json()
    sample = preview["samples"][0]
    assert sample["audio_file"] == f"{sample['id']}.wav" and sample["fields"]["transcript"]
    clip = client.get(f"{API}/{created['id']}/previews/{preview['preview_id']}/files/{sample['audio_file']}")
    assert clip.status_code == 200 and clip.headers["content-type"] == "audio/wav" and clip.content[:4] == b"RIFF"

    assert client.post(f"{API}/{created['id']}/runs", json={"rows": 6, "dataset_name": "commands"}).status_code == 202
    folder = Path(controller.run()["output_path"])
    clips = sorted(p.parent.name for p in folder.rglob("*.wav"))  # dedup may drop a repeated clip of the fake model
    assert set(clips) == {"no", "yes"} and 4 <= len(clips) <= 6
    manifest = (folder / "manifest.csv").read_text().splitlines()
    assert manifest[0].startswith("file,") and len(manifest) == len(clips) + 1
    document = client.get(f"{API}/{created['id']}").json()["document"]
    document["output"]["format"] = "audio_text"
    update = {"name": "commands", "document": document, "base_revision": 1}
    assert client.put(f"{API}/{created['id']}", json=update).status_code == 200
    assert client.post(f"{API}/{created['id']}/runs", json={"rows": 4, "dataset_name": "said"}).status_code == 202
    pairs = Path(controller.run()["output_path"])
    rows = [json.loads(line) for line in (pairs / "manifest.jsonl").read_text().splitlines()]
    assert rows and all((pairs / r["audio"]).is_file() and r["audio"].startswith("audio/") for r in rows)
    assert {r["transcript"] for r in rows} <= {"Yes.", "Yes, please.", "No.", "No, thank you."}


class ChatServer:
    """A local server speaking the OpenAI chat API: answers each request with the rows it asks for."""

    def __init__(self) -> None:
        import re
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        requests: list[dict[str, Any]] = []
        self.requests = requests

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append({"path": self.path, **body})
                user = body["messages"][1]["content"]
                count = int(re.search(r"Write (\d+) different", user).group(1))  # type: ignore[union-attr]
                label = re.search(r"whose label is '([\w-]+)'", user).group(1)  # type: ignore[union-attr]
                topic = user.split("Topic: ", 1)[1].split(".", 1)[0]
                rows = [
                    {"text": f"{label} {topic} case {len(requests)} variant {chr(97 + i) * (i + 1)}"}
                    for i in range(count)
                ]
                answer = {
                    "choices": [{"message": {"content": json.dumps({"rows": rows})}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 300},
                }
                data = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def chat_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[ChatServer]:
    server = ChatServer()
    monkeypatch.setattr(settings, "DATA_GENERATION_LLM_URLS", [server.url])
    yield server
    server.close()


def test_an_llm_generator_previews_estimates_and_runs_with_a_cost_cap(env: Any, chat_server: ChatServer) -> None:
    client, controller = env
    created = _create(
        client,
        "text.llm",
        name="support",
        backend="openai_compatible",
        base_url=chat_server.url,
        model="local-model",
        api_key="",
        price_input=1.0,
        price_output=2.0,
        rows_per_request=5,
    )
    gid = created["id"]
    preview = client.post(f"{API}/{gid}/previews", json={"rows": 10})
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert body["funnel"]["generated"] == 10 and body["generation"]["requests"] == 2
    assert body["generation"]["cost"] == pytest.approx(2 * (200 * 1.0 + 300 * 2.0) / 1e6)
    assert (
        chat_server.requests[0]["path"] == "/v1/chat/completions" and chat_server.requests[0]["model"] == "local-model"
    )
    again = client.post(f"{API}/{gid}/previews", json={"rows": 10}).json()  # the same prompts: answered from the cache
    assert again["generation"]["cached"] == 2 and again["generation"]["cost"] == 0 and len(chat_server.requests) == 2

    estimate = client.get(f"{API}/{gid}/estimate", params={"rows": 100}).json()
    assert estimate["requests"] == 20 and estimate["cost_cap"] == 5.0 and estimate["max_cost"] > 0
    tabular = _create(client, "tabular.classification", name="plain")
    assert client.get(f"{API}/{tabular['id']}/estimate").status_code == 400

    response = client.post(f"{API}/{gid}/runs", json={"rows": 15, "dataset_name": "support-synth", "cost_cap": 2.5})
    assert response.status_code == 202, response.text
    node = controller.started[-1].document["nodes"][0]
    assert node["settings"]["max_cost"] == 2.5
    result = controller.run()
    assert result["rows"] > 0
    run = client.get(f"{API}/{gid}/runs").json()[0]
    assert run["cost"] is not None and run["cost"] > 0
    report = client.get(f"{API}/{gid}/runs/{run['execution_id']}/report").json()
    assert report["generation"]["cost_cap"] == 2.5 and report["generation"]["model"] == "local-model"


def test_an_llm_generator_refuses_a_private_server_nobody_listed(env: Any) -> None:
    client, _ = env
    created = _create(
        client, "text.llm", name="local", backend="openai_compatible", base_url="http://127.0.0.1:9/v1", api_key=""
    )
    preview = client.post(f"{API}/{created['id']}/previews", json={"rows": 5}).json()
    assert preview["funnel"] is None
    assert any("must use https" in d["message"] or "private network" in d["message"] for d in preview["diagnostics"])


def test_a_fitted_generator_learns_from_a_dataset_and_its_run_reports_the_fit(env: Any) -> None:
    """D25 phase 4a: rows drawn from a model fitted to a project table, compared with it by the fidelity verifier."""
    client, controller = env
    source = _kind(client, "tabular.classification")["default_document"]
    real = client.post(API, json={"name": "real-source", "document": {**source, "seed": 11}}).json()
    client.post(f"{API}/{real['id']}/runs", json={"rows": 500, "dataset_name": "churn-real"})
    real_id = controller.run()["dataset_id"]

    kind = _kind(client, "tabular.fitted")
    field = next(f for f in kind["fields"] if f["key"] == "dataset_id")
    assert field["optionsFrom"] == "datasets"
    document = kind["default_document"]
    document["settings"].update({"dataset_id": real_id, "method": "gaussian_copula"})
    document["verifiers"].append({"id": "fidelity", "settings": {"dataset_id": real_id}})
    created = client.post(API, json={"name": "like-churn", "document": document})
    assert created.status_code == 201, created.text
    gid = created.json()["id"]
    assert client.get(f"{API}/{gid}/estimate").status_code == 400  # a fit costs no money: there is no estimate
    client.post(f"{API}/{gid}/runs", json={"rows": 300, "dataset_name": "like-churn"})
    result = controller.run()
    assert result["rows"] > 200
    report = client.get(f"{API}/{gid}/runs/ex-2/report").json()
    fitted = report["generation"]["fitted"]
    assert fitted["method"] == "gaussian_copula" and fitted["train_rows"] == 500 and "label" in fitted["columns"]
    assert report["verifier_metrics"]["fidelity"]["score"] > 0.8
    bad = client.post(
        API, json={"name": "x", "document": {**document, "settings": {**document["settings"], "method": "nope"}}}
    )
    assert bad.status_code == 400 and bad.json()["detail"]["field"].startswith("settings")
