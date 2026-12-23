"""Azure Machine Learning managed online endpoints running the platform's model server image.

The image is pushed to ``image_registry`` (an Azure Container Registry the workspace can pull) with Docker's stored
login (``az acr login --name <registry>``). The endpoint uses key authentication; its one deployment ("blue") runs the
image with the model server's ``/health`` as liveness and readiness route and ``/predict`` as scoring route.
``azure-ai-ml`` and ``azure-identity`` are imported when used. Calls follow the SDK v2 documentation; they have not
been run against a live Azure subscription here (ISS-0197).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any, ClassVar

from pydantic import SecretStr

from backend.core.engines.ml.serving.cloud.base import (
    HEALTH_ROUTE,
    SCORING_ROUTE,
    Builder,
    CloudCredentialsError,
    CloudTargetError,
    ContainerTarget,
    EndpointState,
    EndpointStatus,
    HttpClient,
    InvokeResult,
    Pusher,
    UrllibHttpClient,
    as_predict_body,
    json_credentials,
)
from backend.core.engines.ml.serving.config import DeploymentConfig
from backend.core.engines.ml.serving.deploy import CONTAINER_PORT
from backend.core.engines.ml.serving.logs import LogLine

logger = logging.getLogger(__name__)

DEPLOYMENT_NAME = "blue"
FULL_TRAFFIC = 100
CREDENTIAL_KEYS = ("tenant_id", "client_id", "client_secret")
STATES = {
    "creating": EndpointStatus.CREATING,
    "updating": EndpointStatus.UPDATING,
    "succeeded": EndpointStatus.READY,
    "failed": EndpointStatus.FAILED,
    "canceled": EndpointStatus.FAILED,
    "deleting": EndpointStatus.DELETING,
}
ClientFactory = Callable[[DeploymentConfig, dict[str, str] | None], Any]


def ml_client(config: DeploymentConfig, keys: dict[str, str] | None) -> Any:
    """An ``MLClient`` for the workspace: a service principal from the secret, else ``DefaultAzureCredential``."""
    from azure.ai.ml import MLClient
    from azure.identity import ClientSecretCredential, DefaultAzureCredential

    credential = (
        ClientSecretCredential(keys["tenant_id"], keys["client_id"], keys["client_secret"])
        if keys is not None
        else DefaultAzureCredential()
    )
    return MLClient(credential, config.azure_subscription_id, config.azure_resource_group, config.azure_workspace)


def sdk_entities() -> Any:
    """The ``azure.ai.ml.entities`` module (endpoint, deployment and environment classes)."""
    from azure.ai.ml import entities

    return entities


def _is_missing(exc: Exception) -> bool:
    return type(exc).__name__ == "ResourceNotFoundError"


def _is_auth_failure(exc: Exception) -> bool:
    return type(exc).__name__ in ("ClientAuthenticationError", "CredentialUnavailableError")


class AzureMlTarget(ContainerTarget):
    id: ClassVar[str] = "azure_ml"
    label: ClassVar[str] = "Azure Machine Learning"
    short_label: ClassVar[str] = "Azure ML"
    sdk_modules: ClassVar[tuple[str, ...]] = ("azure.ai.ml", "azure.identity")
    pip_names: ClassVar[tuple[str, ...]] = ("azure-ai-ml", "azure-identity")
    required_settings: ClassVar[tuple[str, ...]] = (
        "image_registry",
        "azure_subscription_id",
        "azure_resource_group",
        "azure_workspace",
    )
    default_instance_type: ClassVar[str] = "Standard_DS3_v2"
    credentials_hint: ClassVar[str] = 'a service principal as JSON {"tenant_id", "client_id", "client_secret"}'
    supports_logs: ClassVar[bool] = True

    def __init__(
        self,
        builder: Builder | None = None,
        pusher: Pusher | None = None,
        client_factory: ClientFactory | None = None,
        entities: Any = None,
        http: HttpClient | None = None,
    ) -> None:
        super().__init__(builder, pusher)
        self._client_factory = client_factory or ml_client
        self._entities = entities
        self._http = http or UrllibHttpClient()

    def _client(self, config: DeploymentConfig, credentials: SecretStr | None) -> Any:
        keys = json_credentials(credentials, CREDENTIAL_KEYS, self.label) if credentials is not None else None
        return self._client_factory(config, keys)

    def _azure(self, call: Callable[[], Any], what: str) -> Any:
        try:
            return call()
        except Exception as exc:  # azure.core's exception classes exist only once the SDK is imported
            if _is_auth_failure(exc):
                raise CloudCredentialsError(
                    f"Azure refused the credentials for {what}: set 'Credentials' to secret://NAME holding "
                    f"{self.credentials_hint}, or sign in for DefaultAzureCredential on the API and workers"
                ) from exc
            raise

    def create_or_update(
        self, name: str, artifact: str, config: DeploymentConfig, credentials: SecretStr | None
    ) -> EndpointState:
        client = self._client(config, credentials)
        entities = self._entities or sdk_entities()
        endpoint = entities.ManagedOnlineEndpoint(name=name, auth_mode="key")
        self._azure(lambda: client.online_endpoints.begin_create_or_update(endpoint).result(), "creating the endpoint")
        route = {"port": CONTAINER_PORT, "path": HEALTH_ROUTE}
        environment = entities.Environment(
            image=artifact,
            inference_config={
                "liveness_route": route,
                "readiness_route": route,
                "scoring_route": {"port": CONTAINER_PORT, "path": SCORING_ROUTE},
            },
        )
        deployment = entities.ManagedOnlineDeployment(
            name=DEPLOYMENT_NAME,
            endpoint_name=name,
            environment=environment,
            instance_type=self.instance_type(config),
            instance_count=config.replicas,
        )
        # Starts the rollout; status() follows it. The traffic is set once the deployment exists.
        self._azure(lambda: client.online_deployments.begin_create_or_update(deployment).result(), "deploying")
        endpoint.traffic = {DEPLOYMENT_NAME: FULL_TRAFFIC}
        client.online_endpoints.begin_create_or_update(endpoint).result()
        return self.status(name, config, credentials)

    def status(self, name: str, config: DeploymentConfig, credentials: SecretStr | None) -> EndpointState:
        client = self._client(config, credentials)
        try:
            endpoint = self._azure(lambda: client.online_endpoints.get(name=name), "reading the endpoint")
        except CloudCredentialsError:
            raise
        except Exception as exc:
            if _is_missing(exc):
                return EndpointState(name=name, status=EndpointStatus.MISSING)
            raise CloudTargetError(f"Azure ML could not read endpoint {name}: {exc}") from exc
        state = str(getattr(endpoint, "provisioning_state", "") or "").lower()
        return EndpointState(
            name=name,
            status=STATES.get(state, EndpointStatus.UNKNOWN),
            url=getattr(endpoint, "scoring_uri", None) or None,
        )

    def invoke(
        self, name: str, config: DeploymentConfig, credentials: SecretStr | None, route: str, body: dict[str, Any]
    ) -> InvokeResult:
        payload = as_predict_body(route, body)  # the endpoint forwards only to the scoring route
        state = self.status(name, config, credentials)
        if state.status != EndpointStatus.READY or not state.url:
            raise CloudTargetError(f"Endpoint {name} is {state.status}, not serving")
        client = self._client(config, credentials)
        key = self._azure(lambda: client.online_endpoints.get_keys(name=name).primary_key, "reading the endpoint key")
        started = time.perf_counter()
        response = self._http.request(
            "POST",
            state.url,
            headers={"Authorization": f"Bearer {key}", "azureml-model-deployment": DEPLOYMENT_NAME},
            json_body=payload,
        )
        answer = response.body
        return InvokeResult(
            status_code=response.status_code,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
            body=answer if isinstance(answer, dict | str) else json.dumps(answer),
        )

    def delete(self, name: str, config: DeploymentConfig, credentials: SecretStr | None) -> None:
        client = self._client(config, credentials)
        try:
            self._azure(lambda: client.online_endpoints.begin_delete(name=name).result(), "deleting the endpoint")
        except CloudCredentialsError:
            raise
        except Exception as exc:
            if not _is_missing(exc):
                raise CloudTargetError(f"Azure ML could not delete endpoint {name}: {exc}") from exc
        logger.info("Deleted Azure ML endpoint %s", name)

    def logs(
        self, name: str, config: DeploymentConfig, credentials: SecretStr | None, since: str | None, limit: int
    ) -> list[LogLine]:
        """The inference server container's last ``limit`` lines (``online_deployments.get_logs``; no times, so
        ``since`` is not used and the caller keeps the lines it had not seen)."""
        try:
            client = self._client(config, credentials)
            text = self._azure(
                lambda: client.online_deployments.get_logs(name=DEPLOYMENT_NAME, endpoint_name=name, lines=limit),
                "reading the deployment's logs",
            )
        except CloudCredentialsError:
            raise
        except Exception as exc:
            if _is_missing(exc):
                return []
            raise CloudTargetError(f"Azure ML could not read the logs of {name}: {exc}") from exc
        return [{"replica": DEPLOYMENT_NAME, "at": None, "text": row} for row in str(text or "").splitlines()]
