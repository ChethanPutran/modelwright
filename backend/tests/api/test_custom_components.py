"""ComponentLibrary (d21): custom components per project; the test runs in a limited child process (ISS-0122)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.core.engines.model_studio import custom_components
from backend.core.engines.model_studio.custom_sandbox import CustomCodeSandboxError, CustomTestRequest
from backend.core.platform.config import settings
from backend.core.tenancy.identity import auth

from .studio_app import studio_app

URL = "/api/v1/model-studio/custom-components"
OTHER = {"X-Project-Id": "p_other"}
GATED: dict[str, Any] = {
    "name": "GatedSpatialAttention",
    "category": "attention",
    "ports": [
        {"direction": "in", "name": "x", "shape": "[B, C, H, W]"},
        {"direction": "out", "name": "y", "shape": "[B, C, H, W]"},
    ],
    "params": [{"name": "kernel_size", "type": "int", "default": 7}],
    "init_source": "self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2)",
    "forward_source": "def forward(self, x):\n    a = x.mean(1, keepdim=True)\n    m = x.amax(1, keepdim=True)\n"
    "    w = self.conv(torch.cat([a, m], 1))\n    return x * torch.sigmoid(w)",
    "shape_rule": "out = x",
}


def _with(**changes: Any) -> dict[str, Any]:
    return {**copy.deepcopy(GATED), **changes}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(settings, "CUSTOM_CODE_EXECUTION", "auto")
    monkeypatch.setattr(auth, "auth_enabled", lambda: False)
    return TestClient(studio_app(tmp_path, monkeypatch))


def test_draft_test_register_and_edit_cycle(client: TestClient) -> None:
    created = client.post(URL, json=GATED)
    assert created.status_code == 201, created.text
    component = created.json()
    assert component["status"] == "draft" and component["ref"] is None and component["last_test"] is None
    assert component["params"] == GATED["params"] and component["source_hash"].startswith("sha256:")
    cid = component["id"]
    assert client.post(f"{URL}/{cid}/register").status_code == 409  # no passing test yet

    tested = client.post(f"{URL}/{cid}/test", json={"input_shapes": {"x": [2, 16, 14, 14]}})
    assert tested.status_code == 200, tested.text
    result = tested.json()
    assert result["ok"] and result["matches_rule"], result
    assert result["output_shapes"] == result["expected_shapes"] == {"y": [2, 16, 14, 14]}
    assert result["parameters"] == 2 * 7 * 7 + 1  # Conv2d(2, 1, 7) weights and bias
    assert client.get(URL).json()[0]["last_test"]["ok"]

    registered = client.post(f"{URL}/{cid}/register").json()
    assert registered["status"] == "registered" and registered["ref"] == "custom.GatedSpatialAttention@1"
    catalog = client.get("/api/v1/model-studio/components").json()
    assert [c["id"] for c in catalog["custom_components"]] == ["custom.GatedSpatialAttention@1"]
    assert client.get("/api/v1/model-studio/components", headers=OTHER).json()["custom_components"] == []

    edited = client.put(f"{URL}/{cid}", json=_with(shape_rule="y = [B, C, H, W]")).json()
    assert edited["status"] == "draft" and edited["ref"] is None and edited["last_test"] is None
    client.post(f"{URL}/{cid}/test", json={})  # default shapes: B=2, other symbols 8
    again = client.post(f"{URL}/{cid}/register").json()
    assert again["ref"] == "custom.GatedSpatialAttention@2"
    assert client.delete(f"{URL}/{cid}").status_code == 204
    assert client.get(URL).json() == []


def test_failing_and_mismatching_tests_are_reported_not_raised(client: TestClient) -> None:
    broken = client.post(
        URL, json=_with(name="Broken", forward_source="def forward(self, x):\n    return x.reshape(-1, 7)")
    ).json()
    result = client.post(f"{URL}/{broken['id']}/test", json={}).json()
    assert result["ok"] is False and "RuntimeError" in result["error"] and "line" in result["error"]
    assert client.post(f"{URL}/{broken['id']}/register").status_code == 409

    halving = _with(name="Halve", shape_rule="y = [B, C, H // 2, W // 2]")
    wrong = client.post(URL, json=halving).json()
    result = client.post(f"{URL}/{wrong['id']}/test", json={"input_shapes": {"x": [1, 4, 8, 8]}}).json()
    assert result["ok"] and not result["matches_rule"] and result["expected_shapes"] == {"y": [1, 4, 4, 4]}

    printing = _with(name="Chatty", forward_source='def forward(self, x):\n    print("{}")\n    return x')
    chatty = client.post(URL, json=printing).json()
    assert client.post(f"{URL}/{chatty['id']}/test", json={}).json()["matches_rule"]

    bad_shape = client.post(f"{URL}/{wrong['id']}/test", json={"input_shapes": {"x": [1, 4]}}).json()
    assert bad_shape["ok"] is False and "rank" in bad_shape["error"]


def test_the_test_process_does_not_see_the_servers_environment(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("S3_SECRET_ACCESS_KEY", "not-for-user-code")
    peek = _with(
        name="Peek",
        forward_source="def forward(self, x):\n    import os\n"
        "    assert 'S3_SECRET_ACCESS_KEY' not in os.environ, 'saw the secret'\n    return x",
    )
    component = client.post(URL, json=peek).json()
    result = client.post(f"{URL}/{component['id']}/test", json={}).json()
    assert result["ok"], result["error"]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"name": "lower"}, "class name"),
        ({"name": "Linear"}, "already exists"),
        ({"category": "nope"}, "category"),
        ({"ports": [{"direction": "in", "name": "x", "shape": "[B]"}]}, "output port"),
        ({"ports": [{"direction": "in", "name": "x", "shape": "B, C"}, GATED["ports"][1]]}, "list"),
        ({"forward_source": "def forward(self, z):\n    return z"}, "input ports"),
        ({"forward_source": "def forward(self, x):\n    return x +"}, "forward"),
        ({"init_source": "self.a = ("}, "__init__"),
        ({"shape_rule": "z = x"}, "not an output port"),
        ({"params": [{"name": "x", "type": "int", "default": 1}]}, "unique"),
    ],
)
def test_invalid_components_are_rejected(client: TestClient, changes: dict[str, Any], message: str) -> None:
    response = client.post(URL, json=_with(**changes))
    assert response.status_code == 422 and message in response.text


def test_names_are_unique_per_project_and_components_stay_in_their_project(client: TestClient) -> None:
    cid = client.post(URL, json=GATED).json()["id"]
    assert client.post(URL, json=GATED).status_code == 422
    assert client.post(URL, json=GATED, headers=OTHER).status_code == 201
    assert len(client.get(URL, headers=OTHER).json()) == 1
    for method, path in [("PUT", ""), ("DELETE", ""), ("POST", "/test"), ("POST", "/register")]:
        body = GATED if method == "PUT" else ({} if path == "/test" else None)
        assert client.request(method, f"{URL}/{cid}{path}", json=body, headers=OTHER).status_code == 404
    assert client.delete(f"{URL}/cc_000000000000").status_code == 404
    assert client.delete(f"{URL}/../etc").status_code in (404, 405)


def test_running_custom_code_follows_the_setting(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    cid = client.post(URL, json=GATED).json()["id"]
    monkeypatch.setattr(settings, "CUSTOM_CODE_ISOLATION", "process")
    monkeypatch.setattr(auth, "auth_enabled", lambda: True)
    refused = client.post(f"{URL}/{cid}/test", json={})
    assert refused.status_code == 403 and "CUSTOM_CODE_EXECUTION" in refused.text
    monkeypatch.setattr(settings, "CUSTOM_CODE_EXECUTION", "on")  # on does not lift the container rule (ISS-0122)
    refused = client.post(f"{URL}/{cid}/test", json={})
    assert refused.status_code == 403 and "CUSTOM_CODE_ISOLATION=container" in refused.text

    seen: list[str] = []

    def fake_container(request: CustomTestRequest, timeout_seconds: int, config: Any) -> dict[str, Any]:
        seen.append(request.class_name)
        return {"ok": True, "output_shapes": {"y": [2, 8, 8, 8]}, "parameters": 99, "error": None}

    monkeypatch.setattr(settings, "CUSTOM_CODE_ISOLATION", "container")
    monkeypatch.setattr(custom_components, "run_in_container", fake_container)
    tested = client.post(f"{URL}/{cid}/test", json={})
    assert tested.status_code == 200 and tested.json()["matches_rule"] and seen == ["GatedSpatialAttention"]

    def no_docker(request: CustomTestRequest, timeout_seconds: int, config: Any) -> dict[str, Any]:
        raise CustomCodeSandboxError("Docker is not reachable")

    monkeypatch.setattr(custom_components, "run_in_container", no_docker)
    unavailable = client.post(f"{URL}/{cid}/test", json={})
    assert unavailable.status_code == 503 and "Docker is not reachable" in unavailable.text
    monkeypatch.setattr(auth, "auth_enabled", lambda: False)
    monkeypatch.setattr(settings, "CUSTOM_CODE_EXECUTION", "off")
    assert client.post(f"{URL}/{cid}/test", json={}).status_code == 403
