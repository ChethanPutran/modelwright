"""Request and response models of the deployment routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract

POLICY_EXAMPLE: dict[str, Any] = {
    "rate_limit_per_minute": 600,
    "rate_limit_burst": 20,
    "max_concurrent": 4,
    "queue_limit": 32,
    "request_timeout_s": 60,
    "max_body_mb": 10,
    "cors_origins": ["https://app.example.com"],
    "store_inputs": True,
    "store_inputs_sample_rate": 0.1,
    "store_inputs_retention_days": 30,
}


class DeploymentDetail(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "summary": {
            "deployment_id": "7f3a2c1e-9b44-4d2a-8f0e-2b1d6c3a9e10",
            "model_name": "retina-classifier",
            "model_version": 3,
            "model_uri": "/app/var/models/optimization/11",
            "target": "docker",
            "target_short_label": "Docker",
            "status": "healthy",
            "replicas_ready": 2,
            "replicas_desired": 2,
            "endpoint": "http://localhost:49213",
            "started_at": "2026-12-17T07:12:00Z",
            "uptime_seconds": 97200,
            "active_rollout_id": None,
            "execution_id": "5b1e0c9a-3f1e-4c55-9a51-0f6c2a1d7e11",
            "node_id": "deploy",
        },
        "target_label": "Docker on this machine",
        "runtime_label": "CPU, int8",
        "routes": ["POST /predict"],
        "api_key_required": True,
        "policy": POLICY_EXAMPLE,
        "health": {
            "status": "ok",
            "checked_at": "2026-12-18T10:31:48Z",
            "age_ms": 12,
            "response_ms": 4.2,
            "path": "/health",
        },
        "traffic_24h": {
            "window": "24h",
            "requests": 4812,
            "error_rate": 0.002,
            "latency_p50_ms": 38,
            "latency_p95_ms": 91,
            "peak_per_minute": 6.1,
        },
        "usage": {"curl": 'curl -H "X-API-Key: $KEY" -F image=@eye.jpg \\\n  http://localhost:49213/predict'},
        "input_kind": "image_folder",
        "candidate_version": 4,
        "last_try": {
            "status_code": 200,
            "elapsed_ms": 41,
            "body": (
                '{\n  "prediction": "Moderate",\n  "probabilities": {\n    "No DR": 0.06, "Mild": 0.11,\n'
                '    "Moderate": 0.71, "Severe": 0.09,\n    "Proliferative": 0.03\n  }\n}'
            ),
        },
    }
    summary: DeploymentSummary
    target_label: str = Field(description="e.g. 'Docker on this machine'")
    runtime_label: str | None = Field(None, description="e.g. 'CPU, int8'")
    routes: list[str] = Field(description="e.g. ['POST /predict']")
    api_key_required: bool
    policy: dict[str, Any] | None = Field(
        None, description="limits, CORS and stored inputs as they are now (PATCH .../policy changes them); None for a cloud endpoint"
    )
    health: DeploymentHealth
    traffic_24h: DeploymentTraffic | None = Field(
        None, description="None until the model server keeps request counters (ISS-0114)"
    )
    usage: dict[str, str] = Field(description="snippets keyed by language ('curl','python'), from serving.usage")
    input_kind: Literal["image_folder", "tabular", "text", "image_text"] = Field(description="drives the Try-it input (file vs JSON; image_text: a picture and a prompt)")
    candidate_version: int | None = Field(
        None, description="newest registered version newer than the deployed one ('Roll out v4...'); None when none"
    )
    last_try: DeploymentTryResponse | None = Field(
        None, description="the last 'Try it' response on this deployment, kept by the server so the pane is not empty"
    )


class DeploymentHealth(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "status": "ok",
        "checked_at": "2026-12-18T10:31:48Z",
        "response_ms": 4.2,
        "path": "/health",
    }
    status: Literal["ok", "failing", "unknown"]
    checked_at: datetime
    age_ms: int | None = Field(None, description="milliseconds since the last check when the API answered")
    response_ms: float | None = Field(None)
    path: str = Field(description="'/health'")


class DeploymentSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "deployment_id": "7f3a2c1e-9b44-4d2a-8f0e-2b1d6c3a9e10",
        "model_name": "retina-classifier",
        "model_version": 3,
        "model_uri": "/app/var/models/optimization/11",
        "target": "docker",
        "target_short_label": "Docker",
        "status": "healthy",
        "replicas_ready": 2,
        "replicas_desired": 2,
        "endpoint": "http://localhost:49213",
        "started_at": "2026-12-17T07:12:00Z",
        "uptime_seconds": 97200,
        "active_rollout_id": None,
        "execution_id": "5b1e0c9a-3f1e-4c55-9a51-0f6c2a1d7e11",
        "node_id": "deploy",
        "error": None,
    }
    deployment_id: str = Field(
        description="id of the deployment step (= deployment job id), shown shortened as dep-7f3a"
    )
    model_name: str | None = Field(None, description="registry name, None when the deployed model is not registered")
    model_version: int | None = Field(None)
    model_uri: str
    target: Literal["docker", "kubernetes", "aws_sagemaker", "azure_ml", "gcp_vertex_ai", "hf_inference_endpoints"] = (
        Field(description="implemented targets only (cloud ids: core/engines/ml/serving/cloud/registry.py)")
    )
    target_short_label: str | None = Field(
        None, description="list label of the target, e.g. 'Docker', 'Kubernetes manifest'"
    )
    status: Literal["healthy", "degraded", "starting", "stopped", "failed", "unknown"] = Field(
        description="'unknown' when Docker cannot be asked or a Kubernetes deployment's readiness is not queried"
    )
    replicas_ready: int
    replicas_desired: int
    endpoint: str | None = Field(None, description="e.g. http://localhost:49213")
    started_at: datetime | None = Field(None, description="for 'up 1 day 3 h'")
    uptime_seconds: int | None = Field(
        None, description="seconds since started_at, computed by the server (the subtitle's 'up 1 day 3 h')"
    )
    active_rollout_id: str | None = Field(None)
    error: str | None = Field(None, description="why the deployment failed (status 'failed'), shown on the screen")
    execution_id: str | None = Field(None, description="the run whose deployment step made it (its Logs link)")
    node_id: str | None = Field(None, description="that deployment step's id in the run")


class DeploymentTraffic(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "window": "24h",
        "requests": 4812,
        "error_rate": 0.002,
        "latency_p50_ms": 38,
        "latency_p95_ms": 91,
        "peak_per_minute": 6.1,
    }
    window: Literal["1h", "24h", "7d", "30d"]
    requests: int
    error_rate: float = Field(description="0..1")
    latency_p50_ms: float | None = Field(None)
    latency_p95_ms: float | None = Field(None)
    peak_per_minute: float | None = Field(None)


class DeploymentDeleteResponse(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "deployment_id": "8a1c2f4e-0b7d-4c5e-9f21-3d6b8e0a7c15",
        "target": "aws_sagemaker",
        "endpoint_name": "mw-8a1c2f4e0b7d",
        "deleted": True,
    }
    deployment_id: str
    target: str
    endpoint_name: str | None = Field(None, description="the cloud endpoint deleted (cloud targets)")
    removed_containers: list[str] | None = Field(None, description="the containers removed (Docker)")
    deleted: bool


class DeploymentTryRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"route": "/predict", "body": {"images": ["/9j/4AAQSkZJRgABAQ..."], "top_k": 5}}
    route: str | None = Field(None, description="e.g. '/predict'")
    body: dict[str, Any] = Field(description="forwarded as JSON; images as base64 strings in 'images'")


class DeploymentTryResponse(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "status_code": 200,
        "elapsed_ms": 41,
        "body": {
            "predictions": [
                {
                    "label": "Moderate",
                    "probabilities": {
                        "No DR": 0.06,
                        "Mild": 0.11,
                        "Moderate": 0.71,
                        "Severe": 0.09,
                        "Proliferative": 0.03,
                    },
                }
            ]
        },
    }
    status_code: int
    elapsed_ms: float
    body: dict[str, Any] | str = Field(description="model server response")


DEPLOYMENTS_EXAMPLE: list[dict[str, Any]] = [
    DeploymentSummary.EXAMPLE,
    {
        "deployment_id": "c41b9e07-5d2a-4f8e-9a63-7e0d1b2c3f48",
        "model_name": "retina-small",
        "model_version": 2,
        "model_uri": "/app/var/models/optimization/8",
        "target": "kubernetes",
        "target_short_label": "Kubernetes manifest",
        "status": "stopped",
        "replicas_ready": 0,
        "replicas_desired": 1,
        "endpoint": None,
        "started_at": None,
        "active_rollout_id": None,
        "execution_id": "5b1e0c9a-3f1e-4c55-9a51-0f6c2a1d7e11",
        "node_id": "deploy",
    },
]


class DeploymentKey(Contract):
    """A per-user API key of a deployment (D26 §5.2). The key itself is shown once, when it is created."""

    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "9f2c41d07a3b8e15",
        "deployment_id": "7f3a1c9e-2b44-4d1c-8a0e-5c3d9e1f7a20",
        "name": "Alice's notebook",
        "prefix": "mw_Qx3k",
        "user_id": "u_1",
        "user_name": "Alice",
        "rate_limit_per_minute": 120,
        "created_at": "2026-12-22T09:00:00Z",
        "expires_at": "2027-03-22T09:00:00Z",
        "last_used_at": None,
        "revoked_at": None,
        "state": "active",
    }
    id: str
    deployment_id: str
    name: str
    prefix: str = Field(description="the first characters of the key, to recognise it in a list")
    user_id: str
    user_name: str
    rate_limit_per_minute: int | None = Field(None, description="overrides the deployment's rate limit for this key")
    created_at: datetime
    expires_at: datetime | None = None
    last_used_at: datetime | None = Field(None, description="last seen by a model server, to a minute's accuracy")
    revoked_at: datetime | None = None
    state: Literal["active", "expired", "revoked"]


class CreateDeploymentKeyRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "Alice's notebook", "expires_in_days": 90, "rate_limit_per_minute": 120}
    name: str = Field(min_length=1, max_length=120)
    expires_in_days: int | None = Field(None, ge=1, le=3650, description="empty = never expires")
    rate_limit_per_minute: int | None = Field(None, ge=1, le=100_000, description="empty = the deployment's limit")


class CreatedDeploymentKey(DeploymentKey):
    """The new key, with its secret once."""

    EXAMPLE: ClassVar[dict[str, Any]] = {**DeploymentKey.EXAMPLE, "key": "mw_Qx3kT0pAx2hZ-example-only", "applied_to": ["llm-model-7f3a1c9e2b44-0"]}
    key: str = Field(description="the API key: send it as X-API-Key or as a bearer token; it cannot be shown again")
    applied_to: list[str] = Field(description="the replicas that already accept it")


class DeploymentPolicyUpdate(Contract):
    """The serving settings to change; the others keep their value. Limits are the deployment stage's
    (``DeploymentConfig``), checked when the change is applied."""

    EXAMPLE: ClassVar[dict[str, Any]] = {"rate_limit_per_minute": 600, "cors_origins": ["https://app.example.com"]}
    rate_limit_per_minute: int | None = None
    rate_limit_burst: int | None = None
    max_concurrent: int | None = None
    queue_limit: int | None = None
    request_timeout_s: int | None = None
    max_body_mb: int | None = None
    cors_origins: list[str] | str | None = Field(None, description="a list, or one line of comma-separated origins")
    store_inputs: bool | None = None
    store_inputs_sample_rate: float | None = None
    store_inputs_retention_days: int | None = None


class DeploymentPolicyResult(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "policy": POLICY_EXAMPLE,
        "applied_to": ["llm-model-7f3a1c9e2b44-0"],
        "problem": None,
    }
    policy: dict[str, Any] = Field(description="the serving settings now")
    applied_to: list[str] = Field(description="the replicas that took the new policy")
    problem: str | None = Field(
        None, description="why the replicas were not told (e.g. none running); they get the policy when they next start"
    )
