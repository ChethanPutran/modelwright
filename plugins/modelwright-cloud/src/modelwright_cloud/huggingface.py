"""Hugging Face Inference Endpoints: the model pushed to a private Hub repository, served by Hugging Face's container.

Endpoints are managed over the REST API (``api.endpoints.huggingface.cloud/v2``) through an injectable HTTP client;
the repository is written with ``huggingface_hub`` (imported when used). Only transformers language models saved by
the platform (``config.json`` and weights) can be served this way: graph models and int8 state dicts need the
platform's own server, so they go to a container target. Calls follow the public API documentation; they have not
been run against a live account here (ISS-0197).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from http import HTTPStatus
from pathlib import Path
from typing import Any, ClassVar

from pydantic import SecretStr

from backend.core.engines.ml.serving.cloud.base import (
    TRY_ROUTES,
    CloudConfigError,
    CloudCredentialsError,
    CloudTarget,
    CloudTargetError,
    EndpointState,
    EndpointStatus,
    HttpClient,
    InvokeResult,
    Report,
    UrllibHttpClient,
)
from backend.core.engines.ml.serving.config import DeploymentConfig

logger = logging.getLogger(__name__)

API_BASE = "https://api.endpoints.huggingface.cloud/v2/endpoint"
INSTANCE_SEPARATOR = ":"  # cloud_instance_type is "<instanceType>:<instanceSize>", e.g. "intel-spr:x2"
STATES = {
    "pending": EndpointStatus.CREATING,
    "initializing": EndpointStatus.CREATING,
    "updating": EndpointStatus.UPDATING,
    "updatefailed": EndpointStatus.FAILED,
    "running": EndpointStatus.READY,
    "failed": EndpointStatus.FAILED,
    "paused": EndpointStatus.UNKNOWN,
    "scaledtozero": EndpointStatus.READY,
}
IGNORED_FILES = ["checkpoints/*", "lora_adapter/*", "*.part"]
Uploader = Callable[[str, Path, SecretStr], None]


def hub_upload(repo_id: str, folder: Path, token: SecretStr) -> None:
    """Create the private model repository (if needed) and upload the model folder to it."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise CloudTargetError("Pushing to the Hub needs the Python package huggingface_hub") from exc
    api = HfApi(token=token.get_secret_value())
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=str(folder), repo_type="model", ignore_patterns=IGNORED_FILES)


class HuggingFaceTarget(CloudTarget):
    id: ClassVar[str] = "hf_inference_endpoints"
    label: ClassVar[str] = "Hugging Face Inference Endpoints"
    short_label: ClassVar[str] = "HF Endpoints"
    sdk_modules: ClassVar[tuple[str, ...]] = ("huggingface_hub",)
    pip_names: ClassVar[tuple[str, ...]] = ("huggingface_hub",)
    required_settings: ClassVar[tuple[str, ...]] = ("hf_namespace", "cloud_region")
    default_instance_type: ClassVar[str] = "intel-spr:x2"
    needs_credentials: ClassVar[bool] = True
    credentials_hint: ClassVar[str] = "a Hugging Face access token with write access"

    def __init__(self, http: HttpClient | None = None, uploader: Uploader | None = None) -> None:
        self._http = http or UrllibHttpClient()
        self._upload = uploader or hub_upload

    def check_model(self, model_path: str) -> None:
        super().check_model(model_path)
        root = Path(model_path)
        if not (root / "config.json").exists():
            raise CloudConfigError(
                f"{self.label} serves transformers models (config.json); {model_path} is not one. "
                f"Deploy a Model Studio model to SageMaker, Azure ML, Vertex AI or Docker"
            )
        if (root / "optimization.json").exists():
            raise CloudConfigError(
                f"{model_path} is an optimized model in the platform's own format, which Hugging Face's container "
                f"cannot load; deploy the model before optimization, or use a container target"
            )

    @staticmethod
    def _task(model_path: str) -> str:
        config = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
        masked = any(str(a).endswith("ForMaskedLM") for a in config.get("architectures") or [])
        return "fill-mask" if masked else "text-generation"

    def _headers(self, credentials: SecretStr | None) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.require_credentials(credentials).get_secret_value()}"}

    def _call(
        self, method: str, url: str, credentials: SecretStr | None, body: Any = None, ok_missing: bool = False
    ) -> Any:
        response = self._http.request(method, url, headers=self._headers(credentials), json_body=body)
        if response.status_code in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN):
            raise CloudCredentialsError(f"Hugging Face refused the token ({response.status_code}) for {method} {url}")
        if response.status_code == HTTPStatus.NOT_FOUND and ok_missing:
            return None
        if response.status_code >= HTTPStatus.BAD_REQUEST:
            detail = response.body.get("error") if isinstance(response.body, dict) else response.body
            raise CloudTargetError(f"Hugging Face answered {response.status_code} to {method} {url}: {detail}")
        return response.body

    def push_artifact(
        self,
        model_path: str,
        deployment_id: str,
        context_root: Path,
        config: DeploymentConfig,
        credentials: SecretStr | None,
        report: Report,
        should_stop: Callable[[], bool],
    ) -> str:
        token = self.require_credentials(credentials)
        repo_id = f"{config.hf_namespace}/{self.endpoint_name(config, deployment_id)}"
        report(20, f"Uploading the model to the private Hub repository {repo_id}")
        self._upload(repo_id, Path(model_path), token)
        return repo_id

    def _body(self, name: str, repo_id: str, config: DeploymentConfig, task: str) -> dict[str, Any]:
        instance_type, _, size = self.instance_type(config).partition(INSTANCE_SEPARATOR)
        return {
            "name": name,
            "type": "protected",
            "provider": {"vendor": config.hf_vendor, "region": config.cloud_region},
            "compute": {
                "accelerator": "gpu" if instance_type.startswith("nvidia") else "cpu",
                "instanceType": instance_type,
                "instanceSize": size or "x1",
                "scaling": {"minReplica": config.replicas, "maxReplica": config.replicas},
            },
            "model": {"repository": repo_id, "framework": "pytorch", "task": task, "image": {"huggingface": {}}},
        }

    def create_or_update(
        self, name: str, artifact: str, config: DeploymentConfig, credentials: SecretStr | None
    ) -> EndpointState:
        base = f"{API_BASE}/{config.hf_namespace}"
        # The task decides Hugging Face's pipeline; artifact is "<namespace>/<repo>" pushed from config.model_path.
        body = self._body(name, artifact, config, self._task(config.model_path))
        existing = self._call("GET", f"{base}/{name}", credentials, ok_missing=True)
        answer = (
            self._call("PUT", f"{base}/{name}", credentials, body)
            if existing is not None
            else self._call("POST", base, credentials, body)
        )
        return self._state(name, answer)

    @staticmethod
    def _state(name: str, answer: Any) -> EndpointState:
        status = (answer or {}).get("status") or {} if isinstance(answer, dict) else {}
        state = str(status.get("state") or "").lower()
        return EndpointState(
            name=name,
            status=STATES.get(state, EndpointStatus.UNKNOWN),
            url=status.get("url") or None,
            message=str(status.get("message") or ""),
        )

    def status(self, name: str, config: DeploymentConfig, credentials: SecretStr | None) -> EndpointState:
        answer = self._call("GET", f"{API_BASE}/{config.hf_namespace}/{name}", credentials, ok_missing=True)
        if answer is None:
            return EndpointState(name=name, status=EndpointStatus.MISSING)
        return self._state(name, answer)

    def invoke(
        self, name: str, config: DeploymentConfig, credentials: SecretStr | None, route: str, body: dict[str, Any]
    ) -> InvokeResult:
        if route not in TRY_ROUTES:
            raise CloudConfigError(f"Route {route} cannot be called on a cloud endpoint ({', '.join(TRY_ROUTES)})")
        state = self.status(name, config, credentials)
        if state.status != EndpointStatus.READY or not state.url:
            raise CloudTargetError(f"Endpoint {name} is {state.status}, not serving")
        if route == "/generate":
            payload = {"inputs": body.get("prompt", ""), "parameters": {k: v for k, v in body.items() if k != "prompt"}}
        elif route == "/fill-mask":
            payload = {"inputs": body.get("text", "")}
        else:
            payload = {"inputs": body.get("inputs", ""), "parameters": body.get("parameters") or {}}
        started = time.perf_counter()
        response = self._http.request("POST", state.url, headers=self._headers(credentials), json_body=payload)
        answer = response.body if isinstance(response.body, dict | str) else {"predictions": response.body}
        return InvokeResult(
            status_code=response.status_code,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
            body=answer if answer is not None else "",
        )

    def delete(self, name: str, config: DeploymentConfig, credentials: SecretStr | None) -> None:
        self._call("DELETE", f"{API_BASE}/{config.hf_namespace}/{name}", credentials, ok_missing=True)
        logger.info("Deleted Hugging Face endpoint %s/%s", config.hf_namespace, name)
