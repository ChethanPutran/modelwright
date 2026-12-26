"""What the assistant is told when Modelwright is down, slow or refuses: one sentence, with nothing internal in it."""

from __future__ import annotations

import pytest

from tests.conftest import API_TOKEN, MCP_TOKEN, RUN_ID, Call, FakeModelwright, error, release_soon
from tests.test_tools import RUN

LIST = "GET /pipelines/definitions"


def _sentence(message: str) -> str:
    assert "\n" not in message and "Traceback" not in message and "Error executing" not in message
    assert API_TOKEN not in message and MCP_TOKEN not in message
    return message


def test_modelwright_down(api: FakeModelwright, call: Call) -> None:
    api.is_down = True
    assert "not running or cannot be reached" in _sentence(error(call("list_pipelines")))


def test_modelwright_slow(api: FakeModelwright, call: Call) -> None:
    api.slow = {LIST}
    release_soon(api)
    assert "did not answer in time" in _sentence(error(call("list_pipelines", call_seconds=0.05)))


def test_token_refused(api: FakeModelwright, call: Call) -> None:
    api.answers[LIST] = (401, {"detail": "Authentication required"})
    assert "set a valid MW_TOKEN" in _sentence(error(call("list_pipelines")))


def test_role_too_low_names_the_role_that_is_needed(api: FakeModelwright, call: Call) -> None:
    api.answers[f"POST {RUN}/pause"] = (403, {"detail": "Your role (viewer) does not allow this (write)"})
    assert "needs the developer role" in _sentence(error(call("control_run", run_id=RUN_ID, action="pause")))
    api.answers[LIST] = [{"id": "pl_1", "name": "retina", "nodes": 1}]
    api.answers["POST /pipelines/execute"] = (403, {"detail": "Your role (developer) does not allow this (deploy)"})
    assert "maintainer" in _sentence(error(call("start_pipeline", pipeline="retina")))


def test_run_not_found(api: FakeModelwright, call: Call) -> None:
    api.answers[f"GET {RUN}"] = (404, {"detail": f"Execution {RUN_ID} not found"})
    assert "did not find it" in _sentence(error(call("get_run", run_id=RUN_ID)))


def test_a_refused_pipeline_keeps_the_reason_but_not_the_server_path(api: FakeModelwright, call: Call) -> None:
    api.answers[LIST] = [{"id": "pl_1", "name": "retina", "nodes": 1}]
    detail = (
        "Prepare: '/home/someone/data/x.csv' is not readable; see http://docs/a/b\nTraceback (most recent call last):"
    )
    api.answers["POST /pipelines/execute"] = (400, {"detail": detail})
    message = _sentence(error(call("start_pipeline", pipeline="retina")))
    assert "x.csv' is not readable" in message and "/home/someone" not in message and "http://docs/a/b" in message


def test_a_server_error_hides_its_text(api: FakeModelwright, call: Call) -> None:
    api.answers[LIST] = (500, {"detail": "sqlite3.OperationalError at /srv/app/x.py"})
    message = _sentence(error(call("list_pipelines")))
    assert "error 500" in message and "sqlite" not in message


@pytest.mark.parametrize("body", [{"hello": "world"}, [{"unexpected": 1}], ["text"]])
def test_an_answer_that_is_not_modelwrights(api: FakeModelwright, call: Call, body: object) -> None:
    api.answers[LIST] = body
    message = _sentence(error(call("list_pipelines")))
    assert "MW_URL" in message or "same version" in message
