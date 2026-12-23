"""Cloud deployment targets with every provider faked: create -> status -> invoke -> delete, settings and credential
checks, the SageMaker serving shim and the catalog's availability. No network, cloud account or Docker is used."""

from __future__ import annotations

import base64
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr, ValidationError

from backend.core.engines.ml.serving.cloud import base, registry
from backend.core.engines.ml.serving.cloud.azure_ml import AzureMlTarget
from backend.core.engines.ml.serving.cloud.base import (
    CloudConfigError,
    CloudCredentialsError,
    CloudTargetUnavailableError,
    EndpointStatus,
    HttpResponse,
    deploy_to_cloud,
)
from backend.core.engines.ml.serving.cloud.huggingface import API_BASE, HuggingFaceTarget
from backend.core.engines.ml.serving.cloud.sagemaker import SHIM, SageMakerTarget
from backend.core.engines.ml.serving.cloud.vertex_ai import VertexAiTarget
from backend.core.engines.ml.serving.config import DeploymentConfig
from backend.core.features.deployment.cloud_endpoints import CloudEndpoints
from backend.core.features.deployment.deployments import DeploymentRequestError, Deployments

DEPLOYMENT_ID = "0f9e8d7c-6b5a-4321-9876-543210fedcba"
NAME = "mw-0f9e8d7c6b5a"
TOKEN = "hf_super_secret_token"
AWS_KEYS = json.dumps({"aws_access_key_id": "AKIAFAKE", "aws_secret_access_key": "very-secret-key"})


def _model(tmp_path: Path, architecture: str = "GPT2LMHeadModel") -> Path:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"architectures": [architecture]}))
    return model


def _no_wait(_: float) -> None:
    return None


def _run(target: Any, config: DeploymentConfig, credentials: SecretStr | None, tmp_path: Path) -> dict[str, Any]:
    messages: list[str] = []
    return deploy_to_cloud(
        target,
        config,
        credentials,
        config.model_path,
        DEPLOYMENT_ID,
        tmp_path / "ctx",
        report=lambda p, m: messages.append(m),
        sleep=_no_wait,
    )


@pytest.fixture
def all_sdks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Azure and Vertex SDKs are not installed here: pretend they are (the providers are faked anyway)."""
    monkeypatch.setattr(base, "sdk_installed", lambda module: True)


class FakeBuilder:
    def __init__(self) -> None:
        self.contexts: list[Path] = []

    def __call__(
        self,
        model_path: str,
        deployment_id: str,
        context_root: Path,
        report: Any,
        should_stop: Any,
        customize: Any = None,
    ) -> tuple[str, Any, Path]:
        ctx = context_root / deployment_id
        ctx.mkdir(parents=True, exist_ok=True)
        (ctx / "Dockerfile").write_text('FROM python:3.12-slim\nCMD ["uvicorn", "server:app"]\n')
        if customize is not None:
            customize(ctx)
        self.contexts.append(ctx)
        return "modelwright/model-0f9e8d7c6b5a:latest", object(), ctx


class FakePusher:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, image: Any, tag: str, registry_: str, report: Any, auth_config: Any = None) -> str:
        self.calls.append({"registry": registry_, "auth": auth_config})
        return f"{registry_}/model-0f9e8d7c6b5a:latest"


# ------------------------------------------------------------------ settings


def test_credentials_must_be_a_secret_reference_and_the_value_is_not_echoed() -> None:
    with pytest.raises(ValidationError) as caught:
        DeploymentConfig(cloud_credentials=TOKEN)
    assert TOKEN not in str(caught.value) and "secret://NAME" in str(caught.value)
    assert DeploymentConfig(cloud_credentials=" secret://HF_TOKEN ").cloud_credentials == "secret://HF_TOKEN"


def test_endpoint_names_must_fit_every_provider() -> None:
    with pytest.raises(ValidationError):
        DeploymentConfig(cloud_endpoint_name="Has_Upper")
    with pytest.raises(ValidationError):
        DeploymentConfig(cloud_endpoint_name="x" * 33)
    assert HuggingFaceTarget.endpoint_name(DeploymentConfig(), DEPLOYMENT_ID) == NAME


def test_missing_settings_are_named_and_api_keys_are_refused(tmp_path: Path) -> None:
    target = SageMakerTarget(builder=FakeBuilder(), pusher=FakePusher())
    config = DeploymentConfig(model_path=str(_model(tmp_path)), deployment_target="aws_sagemaker")
    with pytest.raises(CloudConfigError, match="image_registry, cloud_region, sagemaker_role_arn"):
        _run(target, config, None, tmp_path)
    full = config.model_copy(
        update={
            "image_registry": "1.dkr.ecr.eu-west-1.amazonaws.com",
            "cloud_region": "eu-west-1",
            "sagemaker_role_arn": "arn:aws:iam::1:role/sm",
            "require_api_key": True,
        }
    )
    with pytest.raises(CloudConfigError, match="Require an API key"):
        _run(target, full, None, tmp_path)


# ------------------------------------------------------------------ availability


def test_a_target_without_its_sdk_is_unavailable_with_the_package_to_install(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(base, "sdk_installed", lambda module: not module.startswith(("azure", "google")))
    rows = {row["id"]: row for row in registry.catalog()}
    assert rows["azure_ml"]["available"] is False and "azure-ai-ml" in rows["azure_ml"]["reason"]
    assert rows["gcp_vertex_ai"]["available"] is False and "google-cloud-aiplatform" in rows["gcp_vertex_ai"]["reason"]
    assert rows["aws_sagemaker"]["available"] and rows["hf_inference_endpoints"]["available"]

    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    stage = next(s for s in stage_catalog() if s["id"] == "deployment")
    options = {o["value"]: o for o in stage["fields"][1]["options"]}
    assert options["azure_ml"]["disabled"] and "azure-ai-ml" in options["azure_ml"]["note"]
    assert not options["aws_sagemaker"].get("disabled")
    assert options["edge"]["disabled"]  # still planned

    config = DeploymentConfig(model_path=str(_model(tmp_path)), deployment_target="azure_ml")
    with pytest.raises(CloudTargetUnavailableError, match="azure-ai-ml"):
        _run(AzureMlTarget(), config, None, tmp_path)


def test_an_unknown_cloud_target_is_refused() -> None:
    with pytest.raises(CloudConfigError, match="Unknown cloud target"):
        registry.get_target("ibm_watson")


# ------------------------------------------------------------------ Hugging Face (REST)


class FakeHttp:
    """The Inference Endpoints API: an endpoint that becomes 'running' after two reads."""

    def __init__(self, exists: bool = False, refuse: bool = False) -> None:
        self.calls: list[tuple[str, str, dict[str, str], Any]] = []
        self.exists = exists
        self.refuse = refuse
        self.reads = 0

    def request(
        self, method: str, url: str, *, headers: dict[str, str], json_body: Any = None, timeout: float = 60
    ) -> HttpResponse:
        self.calls.append((method, url, headers, json_body))
        if self.refuse:
            return HttpResponse(status_code=401, body={"error": "bad token"})
        if url == "https://mw.endpoints.huggingface.cloud":
            return HttpResponse(status_code=200, body=[{"generated_text": "hello world"}])
        if method == "GET":
            if not self.exists:
                return HttpResponse(status_code=404, body={"error": "not found"})
            self.reads += 1
            state = "running" if self.reads > 2 else "initializing"
            return HttpResponse(
                status_code=200, body={"status": {"state": state, "url": "https://mw.endpoints.huggingface.cloud"}}
            )
        if method in ("POST", "PUT"):
            self.exists = True
            return HttpResponse(status_code=200, body={"status": {"state": "pending"}})
        if method == "DELETE":
            found = self.exists
            self.exists = False
            return HttpResponse(status_code=202 if found else 404, body=None)
        raise AssertionError(method)


def _hf_config(model: Path, **extra: Any) -> DeploymentConfig:
    return DeploymentConfig(
        model_path=str(model),
        deployment_target="hf_inference_endpoints",
        hf_namespace="acme",
        cloud_region="us-east-1",
        cloud_credentials="secret://HF_TOKEN",
        **extra,
    )


def test_hugging_face_create_status_invoke_delete(tmp_path: Path) -> None:
    http = FakeHttp()
    uploads: list[tuple[str, Path, str]] = []
    target = HuggingFaceTarget(
        http=http, uploader=lambda repo, folder, token: uploads.append((repo, folder, token.get_secret_value()))
    )
    config = _hf_config(_model(tmp_path), replicas=2)
    token = SecretStr(TOKEN)

    result = _run(target, config, token, tmp_path)

    assert result["endpoint"] == "https://mw.endpoints.huggingface.cloud" and result["status"] == "ready"
    assert uploads == [(f"acme/{NAME}", Path(config.model_path), TOKEN)]
    _, url, headers, body = next(c for c in http.calls if c[0] == "POST")
    assert url == f"{API_BASE}/acme" and headers["Authorization"] == f"Bearer {TOKEN}"
    assert body["model"]["repository"] == f"acme/{NAME}" and body["model"]["task"] == "text-generation"
    assert body["compute"]["scaling"] == {"minReplica": 2, "maxReplica": 2}
    assert body["compute"]["instanceType"] == "intel-spr" and body["compute"]["instanceSize"] == "x2"
    assert body["provider"] == {"vendor": "aws", "region": "us-east-1"}

    answer = target.invoke(NAME, config, token, "/generate", {"prompt": "hi", "max_new_tokens": 5})
    assert answer.status_code == 200 and answer.body == {"predictions": [{"generated_text": "hello world"}]}
    assert http.calls[-1][3] == {"inputs": "hi", "parameters": {"max_new_tokens": 5}}

    target.delete(NAME, config, token)
    assert target.status(NAME, config, token).status == EndpointStatus.MISSING
    target.delete(NAME, config, token)  # already gone: not an error


def test_hugging_face_updates_an_existing_endpoint(tmp_path: Path) -> None:
    http = FakeHttp(exists=True)
    target = HuggingFaceTarget(http=http, uploader=lambda *a: None)
    _run(target, _hf_config(_model(tmp_path, "BertForMaskedLM")), SecretStr(TOKEN), tmp_path)
    method, url, _, body = next(c for c in http.calls if c[0] in ("POST", "PUT"))
    assert method == "PUT" and url == f"{API_BASE}/acme/{NAME}" and body["model"]["task"] == "fill-mask"


def test_hugging_face_needs_a_token_and_reports_a_refused_one_without_echoing_it(tmp_path: Path) -> None:
    config = _hf_config(_model(tmp_path))
    with pytest.raises(CloudCredentialsError, match="secret://NAME"):
        _run(HuggingFaceTarget(http=FakeHttp(), uploader=lambda *a: None), config, None, tmp_path)
    with pytest.raises(CloudCredentialsError) as caught:
        HuggingFaceTarget(http=FakeHttp(refuse=True)).status(NAME, config, SecretStr(TOKEN))
    assert TOKEN not in str(caught.value)


def test_hugging_face_refuses_models_its_container_cannot_load(tmp_path: Path) -> None:
    graph = tmp_path / "graph"
    graph.mkdir()
    (graph / "spec.json").write_text("{}")
    target = HuggingFaceTarget(http=FakeHttp(), uploader=lambda *a: None)
    with pytest.raises(CloudConfigError, match="transformers"):
        target.check_model(str(graph))
    model = _model(tmp_path)
    (model / "optimization.json").write_text("{}")
    with pytest.raises(CloudConfigError, match="optimized"):
        target.check_model(str(model))


# ------------------------------------------------------------------ SageMaker (boto3)


class NoCredentialsError(Exception):
    """Named like botocore's, which the target recognises by name."""


class ClientError(Exception):
    def __init__(self, code: str, extra: dict[str, Any] | None = None) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}, **(extra or {})}


class FakeBody:
    def __init__(self, raw: bytes) -> None:
        self.raw = raw

    def read(self) -> bytes:
        return self.raw


class FakeAws:
    """ECR, SageMaker and the SageMaker runtime of one account."""

    def __init__(self, no_credentials: bool = False) -> None:
        self.no_credentials = no_credentials
        self.endpoint: dict[str, Any] | None = None
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.sessions: list[tuple[str, dict[str, str] | None]] = []
        self.describes = 0

    def session(self, region: str, keys: dict[str, str] | None) -> FakeAws:
        self.sessions.append((region, keys))
        return self

    def client(self, service: str) -> FakeAws:
        return self

    def _record(self, name: str, kwargs: dict[str, Any]) -> None:
        if self.no_credentials:
            raise NoCredentialsError("Unable to locate credentials")
        self.calls.append((name, kwargs))

    def get_authorization_token(self) -> dict[str, Any]:
        self._record("get_authorization_token", {})
        return {"authorizationData": [{"authorizationToken": base64.b64encode(b"AWS:ecr-password").decode()}]}

    def create_model(self, **kwargs: Any) -> None:
        self._record("create_model", kwargs)

    def create_endpoint_config(self, **kwargs: Any) -> None:
        self._record("create_endpoint_config", kwargs)

    def create_endpoint(self, **kwargs: Any) -> None:
        self._record("create_endpoint", kwargs)
        self.endpoint = {"EndpointStatus": "Creating"}

    def update_endpoint(self, **kwargs: Any) -> None:
        self._record("update_endpoint", kwargs)

    def describe_endpoint(self, **kwargs: Any) -> dict[str, Any]:
        self._record("describe_endpoint", kwargs)
        if self.endpoint is None:
            raise ClientError("ValidationException")
        self.describes += 1
        if self.describes > 1:
            self.endpoint = {"EndpointStatus": "InService"}
        return self.endpoint

    def invoke_endpoint(self, **kwargs: Any) -> dict[str, Any]:
        self._record("invoke_endpoint", kwargs)
        return {"Body": FakeBody(b'{"predictions": [1]}'), "ResponseMetadata": {"HTTPStatusCode": 200}}

    def delete_endpoint(self, **kwargs: Any) -> None:
        self._record("delete_endpoint", kwargs)
        if self.endpoint is None:
            raise ClientError("ValidationException")
        self.endpoint = None


def _sm_config(model: Path) -> DeploymentConfig:
    return DeploymentConfig(
        model_path=str(model),
        deployment_target="aws_sagemaker",
        cloud_region="eu-west-1",
        image_registry="1.dkr.ecr.eu-west-1.amazonaws.com",
        sagemaker_role_arn="arn:aws:iam::1:role/sm",
        cloud_credentials="secret://AWS_KEYS",
    )


def test_sagemaker_create_status_invoke_delete(tmp_path: Path) -> None:
    aws, builder, pusher = FakeAws(), FakeBuilder(), FakePusher()
    target = SageMakerTarget(builder=builder, pusher=pusher, session_factory=aws.session, clock=lambda: 1700000000)
    config = _sm_config(_model(tmp_path))
    keys = SecretStr(AWS_KEYS)

    result = _run(target, config, keys, tmp_path)

    assert result["status"] == "ready" and result["endpoint_name"] == NAME
    assert pusher.calls == [
        {"registry": config.image_registry, "auth": {"username": "AWS", "password": "ecr-password"}}
    ]
    assert aws.sessions[0] == ("eu-west-1", json.loads(AWS_KEYS))
    calls = dict(aws.calls)
    assert calls["create_model"]["PrimaryContainer"]["Image"] == result["artifact"]
    assert calls["create_model"]["ExecutionRoleArn"] == config.sagemaker_role_arn
    variant = calls["create_endpoint_config"]["ProductionVariants"][0]
    assert variant["InstanceType"] == "ml.m5.large" and variant["InitialInstanceCount"] == 1
    assert calls["create_endpoint"] == {"EndpointName": NAME, "EndpointConfigName": f"{NAME}-1700000000"}

    dockerfile = (builder.contexts[0] / "Dockerfile").read_text()
    assert 'ENTRYPOINT ["python", "/app/sagemaker_serve.py"]' in dockerfile
    assert (builder.contexts[0] / "sagemaker_serve.py").read_text() == SHIM

    answer = target.invoke(NAME, config, keys, "/generate", {"prompt": "hi"})
    assert answer.body == {"predictions": [1]}
    sent = aws.calls[-1][1]
    assert sent["CustomAttributes"] == "route=/generate" and json.loads(sent["Body"]) == {"prompt": "hi"}

    _run(target, config, keys, tmp_path)  # a second deployment points the endpoint at a new config
    assert [c[0] for c in aws.calls].count("update_endpoint") == 1 and "create_endpoint" in dict(aws.calls)

    target.delete(NAME, config, keys)
    assert target.status(NAME, config, keys).status == EndpointStatus.MISSING
    target.delete(NAME, config, keys)  # already gone


def test_sagemaker_without_usable_credentials_says_how_to_add_them(tmp_path: Path) -> None:
    target = SageMakerTarget(builder=FakeBuilder(), pusher=FakePusher(), session_factory=FakeAws(True).session)
    with pytest.raises(CloudCredentialsError, match="secret://NAME"):
        _run(target, _sm_config(_model(tmp_path)), None, tmp_path)
    partial = SecretStr('{"aws_access_key_id": "AKIA"}')
    with pytest.raises(CloudCredentialsError, match="aws_secret_access_key"):
        SageMakerTarget(session_factory=FakeAws().session).status(NAME, _sm_config(tmp_path), partial)


def test_sagemaker_shim_maps_ping_and_invocations_onto_the_model_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    (tmp_path / "server.py").write_text(
        "seen = []\nasync def app(scope, receive, send):\n    seen.append((scope['method'], scope['path']))\n"
    )
    (tmp_path / "sagemaker_serve.py").write_text(SHIM)
    monkeypatch.syspath_prepend(str(tmp_path))
    for module in ("server", "sagemaker_serve"):
        sys.modules.pop(module, None)
    shim = importlib.import_module("sagemaker_serve")
    server = importlib.import_module("server")

    def scope(method: str, path: str, attributes: str = "") -> dict[str, Any]:
        headers = [(b"x-amzn-sagemaker-custom-attributes", attributes.encode())] if attributes else []
        return {"type": "http", "method": method, "path": path, "raw_path": path.encode(), "headers": headers}

    for item in (
        scope("GET", "/ping"),
        scope("POST", "/invocations"),
        scope("POST", "/invocations", "route=/generate"),
        scope("POST", "/invocations", "route=/admin"),
    ):
        asyncio.run(shim.app(item, None, None))
    assert server.seen == [("GET", "/health"), ("POST", "/predict"), ("POST", "/generate"), ("POST", "/predict")]
    for module in ("server", "sagemaker_serve"):
        sys.modules.pop(module, None)


# ------------------------------------------------------------------ Azure ML (azure-ai-ml)


class ResourceNotFoundError(Exception):
    pass


class FakePoller:
    def __init__(self, value: Any = None) -> None:
        self.value = value

    def result(self) -> Any:
        return self.value


class FakeEntities:
    class ManagedOnlineEndpoint:
        def __init__(self, name: str, auth_mode: str) -> None:
            self.name, self.auth_mode, self.traffic = name, auth_mode, {}

    class ManagedOnlineDeployment:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class Environment:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)


class FakeAzure:
    def __init__(self) -> None:
        self.endpoint: Any = None
        self.deployment: Any = None
        self.online_endpoints = self
        self.online_deployments = _Deployments(self)
        self.factory_calls: list[dict[str, str] | None] = []

    def factory(self, config: DeploymentConfig, keys: dict[str, str] | None) -> FakeAzure:
        self.factory_calls.append(keys)
        return self

    def begin_create_or_update(self, endpoint: Any) -> FakePoller:
        endpoint.provisioning_state = "Succeeded"
        endpoint.scoring_uri = f"https://{endpoint.name}.westeurope.inference.ml.azure.com/score"
        self.endpoint = endpoint
        return FakePoller(endpoint)

    def get(self, name: str) -> Any:
        if self.endpoint is None:
            raise ResourceNotFoundError(name)
        return self.endpoint

    def get_keys(self, name: str) -> Any:
        return type("Keys", (), {"primary_key": "endpoint-key"})()

    def begin_delete(self, name: str) -> FakePoller:
        if self.endpoint is None:
            raise ResourceNotFoundError(name)
        self.endpoint = None
        return FakePoller()


class _Deployments:
    def __init__(self, owner: FakeAzure) -> None:
        self.owner = owner

    def begin_create_or_update(self, deployment: Any) -> FakePoller:
        self.owner.deployment = deployment
        return FakePoller(deployment)


class RecordingHttp:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, str], Any]] = []

    def request(
        self, method: str, url: str, *, headers: dict[str, str], json_body: Any = None, timeout: float = 60
    ) -> HttpResponse:
        self.calls.append((method, url, headers, json_body))
        return HttpResponse(status_code=200, body={"predictions": ["ok"]})


def test_azure_ml_create_status_invoke_delete(tmp_path: Path, all_sdks: None) -> None:
    azure, http, pusher = FakeAzure(), RecordingHttp(), FakePusher()
    target = AzureMlTarget(
        builder=FakeBuilder(), pusher=pusher, client_factory=azure.factory, entities=FakeEntities, http=http
    )
    config = DeploymentConfig(
        model_path=str(_model(tmp_path)),
        deployment_target="azure_ml",
        replicas=2,
        image_registry="acme.azurecr.io",
        azure_subscription_id="sub",
        azure_resource_group="rg",
        azure_workspace="ws",
        cloud_credentials="secret://AZURE_SP",
    )
    creds = SecretStr(json.dumps({"tenant_id": "t", "client_id": "c", "client_secret": "s"}))

    result = _run(target, config, creds, tmp_path)

    assert result["status"] == "ready" and result["endpoint"].endswith("/score")
    assert pusher.calls[0]["auth"] is None  # Docker's stored login to the ACR
    assert azure.factory_calls[0] == {"tenant_id": "t", "client_id": "c", "client_secret": "s"}
    deployment = azure.deployment
    assert deployment.instance_count == 2 and deployment.instance_type == "Standard_DS3_v2"
    assert deployment.environment.inference_config["scoring_route"] == {"port": 8000, "path": "/predict"}
    assert azure.endpoint.traffic == {"blue": 100} and azure.endpoint.auth_mode == "key"

    answer = target.invoke(NAME, config, creds, "/generate", {"prompt": "hi", "max_new_tokens": 3})
    assert answer.body == {"predictions": ["ok"]}
    _, url, headers, body = http.calls[-1]
    assert url == result["endpoint"] and headers["Authorization"] == "Bearer endpoint-key"
    assert body == {"inputs": "hi", "parameters": {"max_new_tokens": 3}}
    with pytest.raises(CloudConfigError):
        target.invoke(NAME, config, creds, "/admin", {})

    target.delete(NAME, config, creds)
    assert target.status(NAME, config, creds).status == EndpointStatus.MISSING
    target.delete(NAME, config, creds)


def test_azure_ml_credentials_secret_must_hold_a_service_principal(tmp_path: Path, all_sdks: None) -> None:
    target = AzureMlTarget(client_factory=FakeAzure().factory, entities=FakeEntities)
    config = DeploymentConfig(azure_subscription_id="s", azure_resource_group="r", azure_workspace="w")
    with pytest.raises(CloudCredentialsError, match="client_secret") as caught:
        target.status(NAME, config, SecretStr('{"tenant_id": "t", "client_id": "c", "password": "p4ss"}'))
    assert "p4ss" not in str(caught.value)
    with pytest.raises(CloudCredentialsError, match="not JSON"):
        target.status(NAME, config, SecretStr("p4ss-not-json"))


# ------------------------------------------------------------------ Vertex AI (google-cloud-aiplatform)


class FakeVertexEndpoint:
    def __init__(self, store: FakeAiplatform, display_name: str) -> None:
        self.store, self.display_name = store, display_name
        self.resource_name = f"projects/p/locations/europe-west4/endpoints/{len(store.endpoints) + 1}"
        self.models: list[Any] = []
        self.reads = 0

    def list_models(self) -> list[Any]:
        self.reads += 1
        return self.models if self.reads > 1 else []

    def raw_predict(self, body: bytes, headers: dict[str, str]) -> Any:
        self.store.raw.append(json.loads(body))
        return type("Response", (), {"status_code": 200, "content": b'{"predictions": ["v"]}'})()

    def undeploy_all(self) -> None:
        self.models = []

    def delete(self) -> None:
        self.store.endpoints.remove(self)


class FakeAiplatform:
    def __init__(self) -> None:
        self.endpoints: list[FakeVertexEndpoint] = []
        self.inits: list[dict[str, Any]] = []
        self.uploads: list[dict[str, Any]] = []
        self.deploys: list[dict[str, Any]] = []
        self.raw: list[Any] = []
        store = self

        class Model:
            @staticmethod
            def upload(**kwargs: Any) -> Any:
                store.uploads.append(kwargs)
                return Model()

            def deploy(self, endpoint: FakeVertexEndpoint, **kwargs: Any) -> None:
                store.deploys.append(kwargs)
                endpoint.models.append(self)

        class Endpoint:
            @staticmethod
            def list(filter: str) -> list[FakeVertexEndpoint]:
                return [e for e in store.endpoints if f'display_name="{e.display_name}"' == filter]

            @staticmethod
            def create(display_name: str) -> FakeVertexEndpoint:
                endpoint = FakeVertexEndpoint(store, display_name)
                store.endpoints.append(endpoint)
                return endpoint

        self.Model, self.Endpoint = Model, Endpoint

    def init(self, **kwargs: Any) -> None:
        self.inits.append(kwargs)


def test_vertex_ai_create_status_invoke_delete(tmp_path: Path, all_sdks: None) -> None:
    sdk, pusher = FakeAiplatform(), FakePusher()
    loaded: list[str | None] = []

    def load(credentials: SecretStr | None) -> str:
        loaded.append(credentials.get_secret_value() if credentials else None)
        return "google-creds"

    target = VertexAiTarget(
        builder=FakeBuilder(),
        pusher=pusher,
        aiplatform=sdk,
        credentials_loader=load,
        token_of=lambda creds: "oauth-token",
    )
    config = DeploymentConfig(
        model_path=str(_model(tmp_path)),
        deployment_target="gcp_vertex_ai",
        image_registry="europe-west4-docker.pkg.dev/p/models",
        gcp_project="p",
        cloud_region="europe-west4",
        cloud_credentials="secret://GCP_SA",
    )
    creds = SecretStr('{"type": "service_account"}')

    result = _run(target, config, creds, tmp_path)

    assert result["status"] == "ready" and result["endpoint"].endswith("/endpoints/1:rawPredict")
    assert pusher.calls[0]["auth"] == {"username": "oauth2accesstoken", "password": "oauth-token"}
    assert sdk.inits[0] == {"project": "p", "location": "europe-west4", "credentials": "google-creds"}
    upload = sdk.uploads[0]
    assert upload["serving_container_predict_route"] == "/predict" and upload["serving_container_ports"] == [8000]
    assert sdk.deploys[0]["machine_type"] == "n1-standard-2" and sdk.deploys[0]["sync"] is False

    assert target.invoke(NAME, config, creds, "/fill-mask", {"text": "a [MASK]"}).body == {"predictions": ["v"]}
    assert sdk.raw[-1] == {"inputs": "a [MASK]", "parameters": {}}

    target.delete(NAME, config, creds)
    assert target.status(NAME, config, creds).status == EndpointStatus.MISSING
    target.delete(NAME, config, creds)


# ------------------------------------------------------------------ the Deployments screen


class FakeTarget:
    id = "hf_inference_endpoints"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str | None]] = []

    def require_available(self) -> None:
        return None

    @staticmethod
    def endpoint_name(config: DeploymentConfig, deployment_id: str) -> str:
        return HuggingFaceTarget.endpoint_name(config, deployment_id)

    def invoke(
        self, name: str, config: DeploymentConfig, credentials: SecretStr | None, route: str, body: dict[str, Any]
    ) -> base.InvokeResult:
        self.calls.append(("invoke", name, credentials.get_secret_value() if credentials else None))
        return base.InvokeResult(status_code=200, elapsed_ms=1.0, body={"predictions": [route]})

    def delete(self, name: str, config: DeploymentConfig, credentials: SecretStr | None) -> None:
        self.calls.append(("delete", name, credentials.get_secret_value() if credentials else None))


class FakeRunStore:
    def __init__(self, steps: list[dict[str, Any]]) -> None:
        self._steps = steps

    async def deployment_policies(self, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        return {}

    async def steps(
        self,
        step_types: Any = None,
        project_id: Any = None,
        job_id: Any = None,
        limit: int = 200,
        include_removed: bool = True,
    ) -> list[dict[str, Any]]:
        return self._steps

    async def mark_job_removed(self, job_id: str, project_id: str, kind: str) -> None:
        self.removed = [*getattr(self, "removed", []), job_id]


def _step(target: str) -> dict[str, Any]:
    return {
        "job_id": DEPLOYMENT_ID,
        "status": "completed",
        "outputs": {"endpoint": "https://x"},
        "settings": {
            "deployment_target": target,
            "cloud_credentials": "secret://HF_TOKEN",
            "hf_namespace": "acme",
            "cloud_region": "us-east-1",
        },
    }


def test_try_it_and_delete_of_a_cloud_deployment_read_the_project_secret() -> None:
    import asyncio

    reads: list[tuple[str, str, str]] = []

    async def secrets(project_id: str, name: str, reader: str) -> str:
        reads.append((project_id, name, reader))
        return TOKEN

    target = FakeTarget()
    cloud = CloudEndpoints(secrets=secrets, targets=lambda target_id: target)
    deployments = Deployments(FakeRunStore([_step("hf_inference_endpoints")]), None, cloud=cloud)

    answer = asyncio.run(deployments.try_request("proj", DEPLOYMENT_ID, "/generate", {"prompt": "hi"}))
    assert answer["body"] == {"predictions": ["/generate"]}
    deleted = asyncio.run(deployments.delete("proj", DEPLOYMENT_ID))
    assert deleted == {
        "deployment_id": DEPLOYMENT_ID,
        "target": "hf_inference_endpoints",
        "endpoint_name": NAME,
        "deleted": True,
    }
    assert target.calls == [("invoke", NAME, TOKEN), ("delete", NAME, TOKEN)]
    assert reads[0][:2] == ("proj", "HF_TOKEN") and "Deployments screen" in reads[0][2]


def test_a_denied_secret_is_a_credentials_error_and_kubernetes_is_not_deleted_here() -> None:
    import asyncio

    async def denied(project_id: str, name: str, reader: str) -> str:
        raise PermissionError("Secret HF_TOKEN cannot be read by this step: not allowed for the deployment stage")

    cloud = CloudEndpoints(secrets=denied, targets=lambda target_id: FakeTarget())
    deployments = Deployments(FakeRunStore([_step("hf_inference_endpoints")]), None, cloud=cloud)
    with pytest.raises(CloudCredentialsError, match="not allowed"):
        asyncio.run(deployments.delete("proj", DEPLOYMENT_ID))
    k8s = Deployments(FakeRunStore([_step("kubernetes")]), None, cloud=cloud)
    with pytest.raises(DeploymentRequestError, match="kubectl delete"):
        asyncio.run(k8s.delete("proj", DEPLOYMENT_ID))


def test_the_stage_reads_credentials_only_from_the_step_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.features.stages import deployment as stage

    monkeypatch.setattr(stage, "step_secret", lambda name: {"HF_TOKEN": TOKEN}[name])
    assert stage.cloud_credentials("") is None
    credentials = stage.cloud_credentials("secret://HF_TOKEN")
    assert credentials is not None and credentials.get_secret_value() == TOKEN and TOKEN not in repr(credentials)


# ------------------------------------------------------------------ server output (ISS-0547)


class FakeCloudWatch:
    """``filter_log_events`` of one log group, two pages; a missing group is a ResourceNotFoundException."""

    def __init__(self, exists: bool = True) -> None:
        self.exists = exists
        self.queries: list[dict[str, Any]] = []

    def session(self, region: str, keys: dict[str, str] | None) -> FakeCloudWatch:
        return self

    def client(self, service: str) -> FakeCloudWatch:
        assert service == "logs"
        return self

    def filter_log_events(self, **query: Any) -> dict[str, Any]:
        self.queries.append(dict(query))
        if not self.exists:
            raise ClientError("ResourceNotFoundException")
        if "nextToken" not in query:
            return {
                "events": [{"logStreamName": "AllTraffic/i-1", "timestamp": 1798000000000, "message": "up\n"}],
                "nextToken": "t2",
            }
        return {"events": [{"logStreamName": "AllTraffic/i-2", "timestamp": 1798000001500, "message": "POST 200"}]}


def test_sagemaker_reads_cloudwatch_from_the_last_line_given(tmp_path: Path) -> None:
    aws = FakeCloudWatch()
    target = SageMakerTarget(builder=FakeBuilder(), pusher=FakePusher(), session_factory=aws.session)
    config = _sm_config(_model(tmp_path))
    lines = target.logs(NAME, config, None, "2026-12-23T07:00:00.000Z", 100)
    assert [(x["replica"], x["text"]) for x in lines] == [("AllTraffic/i-1", "up"), ("AllTraffic/i-2", "POST 200")]
    assert lines[0]["at"] == "2026-12-23T04:26:40.000Z"
    assert aws.queries[0]["logGroupName"] == f"/aws/sagemaker/Endpoints/{NAME}"
    assert aws.queries[0]["startTime"] == 1798009200000 and aws.queries[1]["nextToken"] == "t2"
    assert target.logs(NAME, config, None, None, 1)[0]["text"] == "up"  # one page is enough
    missing = SageMakerTarget(builder=FakeBuilder(), pusher=FakePusher(), session_factory=FakeCloudWatch(False).session)
    assert missing.logs(NAME, config, None, None, 100) == []  # nothing written yet


def test_azure_ml_reads_the_deployments_last_lines(tmp_path: Path, all_sdks: None) -> None:
    azure = FakeAzure()
    asked: list[dict[str, Any]] = []

    def get_logs(**kwargs: Any) -> str:
        asked.append(kwargs)
        return "Booting\nGET /health 200\n"

    azure.online_deployments.get_logs = get_logs  # type: ignore[attr-defined]
    target = AzureMlTarget(
        builder=FakeBuilder(), pusher=FakePusher(), client_factory=azure.factory, entities=FakeEntities
    )
    config = DeploymentConfig(
        model_path=str(_model(tmp_path)),
        deployment_target="azure_ml",
        image_registry="a.azurecr.io",
        azure_subscription_id="s",
        azure_resource_group="rg",
        azure_workspace="ws",
    )
    lines = target.logs(NAME, config, None, None, 50)
    assert [x["text"] for x in lines] == ["Booting", "GET /health 200"] and lines[0]["at"] is None
    assert asked == [{"name": "blue", "endpoint_name": NAME, "lines": 50}]

    def missing(**kwargs: Any) -> str:
        raise ResourceNotFoundError(NAME)

    azure.online_deployments.get_logs = missing  # type: ignore[attr-defined]
    assert target.logs(NAME, config, None, None, 50) == []


def test_vertex_ai_reads_the_endpoints_entries_from_cloud_logging(tmp_path: Path, all_sdks: None) -> None:
    sdk = FakeAiplatform()
    sdk.Endpoint.create(display_name=NAME)
    sent: list[tuple[str, dict[str, str], Any]] = []

    class LoggingApi:
        status = 200

        def request(
            self, method: str, url: str, *, headers: dict[str, str], json_body: Any = None, timeout: float = 60
        ) -> HttpResponse:
            sent.append((url, headers, json_body))
            entries = [  # newest first, as asked
                {
                    "timestamp": "2026-12-23T07:00:02.123456789Z",
                    "jsonPayload": {"msg": "POST /predict"},
                    "resource": {"labels": {"deployed_model_id": "m1"}},
                },
                {"timestamp": "2026-12-23T07:00:01Z", "textPayload": "started\n"},
            ]
            return HttpResponse(status_code=self.status, body={"entries": entries})

    api = LoggingApi()
    target = VertexAiTarget(
        builder=FakeBuilder(),
        pusher=FakePusher(),
        aiplatform=sdk,
        credentials_loader=lambda c: "creds",
        token_of=lambda c: "oauth-token",
        http=api,
    )
    config = DeploymentConfig(
        model_path=str(_model(tmp_path)),
        deployment_target="gcp_vertex_ai",
        gcp_project="p",
        cloud_region="europe-west4",
        image_registry="europe-west4-docker.pkg.dev/p/m",
    )
    lines = target.logs(NAME, config, None, "2026-12-23T07:00:00.000Z", 20)
    assert [(x["at"], x["replica"], x["text"]) for x in lines] == [
        ("2026-12-23T07:00:01.000Z", "1", "started"),
        ("2026-12-23T07:00:02.123Z", "m1", '{"msg": "POST /predict"}'),
    ]
    url, headers, body = sent[0]
    assert url == "https://logging.googleapis.com/v2/entries:list" and headers["Authorization"] == "Bearer oauth-token"
    assert body["resourceNames"] == ["projects/p"] and body["pageSize"] == 20
    assert (
        'resource.labels.endpoint_id="1"' in body["filter"]
        and 'timestamp>="2026-12-23T07:00:00.000Z"' in body["filter"]
    )
    api.status = 403
    with pytest.raises(CloudCredentialsError, match="Logs Viewer"):
        target.logs(NAME, config, None, None, 20)
    assert target.logs("mw-unknown", config, None, None, 20) == []  # no such endpoint


def test_hugging_face_has_no_log_reader() -> None:
    assert not HuggingFaceTarget.supports_logs
    assert {t for t, cls in registry.CLOUD_TARGETS.items() if cls.supports_logs} == {
        "aws_sagemaker",
        "azure_ml",
        "gcp_vertex_ai",
    }
