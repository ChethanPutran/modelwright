"""Google Cloud Vertex AI endpoints running the platform's model server image from Artifact Registry.

The image is uploaded as a Vertex model with the model server's ``/predict`` and ``/health`` routes and port, then
deployed to an endpoint whose display name is the endpoint name (created when missing). 'Try it' uses ``rawPredict``,
which passes the body to the container unchanged. ``google-cloud-aiplatform`` is imported when used; the push logs in
to Artifact Registry with an OAuth token of the same credentials. Calls follow the SDK documentation; they have not
been run against a live Google Cloud project here (ISS-0197).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from typing import Any, ClassVar

from pydantic import SecretStr

from backend.core.engines.ml.serving.cloud.base import (
    HEALTH_ROUTE,
    LOG_LOOKBACK_SECONDS,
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
    decode_body,
)
from backend.core.engines.ml.serving.config import DeploymentConfig
from backend.core.engines.ml.serving.deploy import CONTAINER_PORT
from backend.core.engines.ml.serving.logs import LogLine, iso_utc

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]
FULL_TRAFFIC = 100
LOGGING_URL = "https://logging.googleapis.com/v2/entries:list"
LOG_RESOURCE = "aiplatform.googleapis.com/Endpoint"  # the prediction containers' output, by endpoint id
SERVICE_ACCOUNT_KEYS = ("type", "client_email", "private_key")
CredentialsLoader = Callable[[SecretStr | None], Any]


def google_credentials(credentials: SecretStr | None) -> Any:
    """A service account from the secret (its JSON key file), else Application Default Credentials."""
    import google.auth
    from google.oauth2 import service_account

    if credentials is None:
        found, _ = google.auth.default(scopes=SCOPES)
        return found
    try:
        info = json.loads(credentials.get_secret_value())
    except ValueError:
        raise CloudCredentialsError("The Vertex AI credentials secret is not a service account JSON key") from None
    if not isinstance(info, dict) or any(not info.get(key) for key in SERVICE_ACCOUNT_KEYS):
        raise CloudCredentialsError(
            f"The Vertex AI credentials secret must be a service account JSON key ({', '.join(SERVICE_ACCOUNT_KEYS)})"
        )
    from_info: Callable[..., Any] = service_account.Credentials.from_service_account_info  # untyped in google-auth
    return from_info(info, scopes=SCOPES)


def access_token(google_creds: Any) -> str:
    from google.auth.transport.requests import Request

    google_creds.refresh(Request())
    return str(google_creds.token)


def sdk_module() -> Any:
    from google.cloud import aiplatform

    return aiplatform


def _is_auth_failure(exc: Exception) -> bool:
    return type(exc).__name__ in ("DefaultCredentialsError", "RefreshError", "Unauthenticated", "PermissionDenied")


class VertexAiTarget(ContainerTarget):
    id: ClassVar[str] = "gcp_vertex_ai"
    label: ClassVar[str] = "Google Cloud Vertex AI"
    short_label: ClassVar[str] = "Vertex AI"
    sdk_modules: ClassVar[tuple[str, ...]] = ("google.cloud.aiplatform",)
    pip_names: ClassVar[tuple[str, ...]] = ("google-cloud-aiplatform",)
    required_settings: ClassVar[tuple[str, ...]] = ("image_registry", "gcp_project", "cloud_region")
    default_instance_type: ClassVar[str] = "n1-standard-2"
    credentials_hint: ClassVar[str] = "a service account JSON key"
    supports_logs: ClassVar[bool] = True

    def __init__(
        self,
        builder: Builder | None = None,
        pusher: Pusher | None = None,
        aiplatform: Any = None,
        credentials_loader: CredentialsLoader | None = None,
        token_of: Callable[[Any], str] | None = None,
        http: HttpClient | None = None,
    ) -> None:
        super().__init__(builder, pusher)
        self._aiplatform = aiplatform
        self._load_credentials = credentials_loader or google_credentials
        self._token_of = token_of or access_token
        self._http = http or UrllibHttpClient()

    def _google(self, call: Callable[[], Any], what: str) -> Any:
        try:
            return call()
        except CloudCredentialsError:
            raise
        except Exception as exc:  # google.auth / api_core classes exist only once the SDK is imported
            if _is_auth_failure(exc):
                raise CloudCredentialsError(
                    f"Google Cloud refused the credentials for {what}: set 'Credentials' to secret://NAME holding "
                    f"{self.credentials_hint}, or set up Application Default Credentials on the API and workers"
                ) from exc
            raise

    def _sdk(self, config: DeploymentConfig, credentials: SecretStr | None) -> Any:
        aiplatform = self._aiplatform or sdk_module()
        google_creds = self._google(lambda: self._load_credentials(credentials), "loading the credentials")
        aiplatform.init(project=config.gcp_project, location=config.cloud_region, credentials=google_creds)
        return aiplatform

    def registry_auth(self, config: DeploymentConfig, credentials: SecretStr | None) -> dict[str, str] | None:
        google_creds = self._google(lambda: self._load_credentials(credentials), "the Artifact Registry login")
        token = self._google(lambda: self._token_of(google_creds), "the Artifact Registry login")
        return {"username": "oauth2accesstoken", "password": token}

    @staticmethod
    def _find(aiplatform: Any, name: str) -> Any:
        found = aiplatform.Endpoint.list(filter=f'display_name="{name}"')
        return found[0] if found else None

    def create_or_update(
        self, name: str, artifact: str, config: DeploymentConfig, credentials: SecretStr | None
    ) -> EndpointState:
        aiplatform = self._sdk(config, credentials)
        model = self._google(
            lambda: aiplatform.Model.upload(
                display_name=name,
                serving_container_image_uri=artifact,
                serving_container_predict_route=SCORING_ROUTE,
                serving_container_health_route=HEALTH_ROUTE,
                serving_container_ports=[CONTAINER_PORT],
            ),
            "uploading the model",
        )
        endpoint = self._find(aiplatform, name) or aiplatform.Endpoint.create(display_name=name)
        # sync=False: the deployment takes minutes; status() follows it and the stage can be stopped meanwhile.
        model.deploy(
            endpoint=endpoint,
            machine_type=self.instance_type(config),
            min_replica_count=config.replicas,
            max_replica_count=config.replicas,
            traffic_percentage=FULL_TRAFFIC,
            sync=False,
        )
        return EndpointState(name=name, status=EndpointStatus.CREATING)

    def status(self, name: str, config: DeploymentConfig, credentials: SecretStr | None) -> EndpointState:
        aiplatform = self._sdk(config, credentials)
        endpoint = self._google(lambda: self._find(aiplatform, name), "reading the endpoint")
        if endpoint is None:
            return EndpointState(name=name, status=EndpointStatus.MISSING)
        deployed = endpoint.list_models()
        url = f"https://{config.cloud_region}-aiplatform.googleapis.com/v1/{endpoint.resource_name}:rawPredict"
        return EndpointState(
            name=name,
            status=EndpointStatus.READY if deployed else EndpointStatus.CREATING,
            url=url,
            message="" if deployed else "the model is being deployed",
        )

    def invoke(
        self, name: str, config: DeploymentConfig, credentials: SecretStr | None, route: str, body: dict[str, Any]
    ) -> InvokeResult:
        payload = as_predict_body(route, body)  # rawPredict goes to the predict route
        aiplatform = self._sdk(config, credentials)
        endpoint = self._google(lambda: self._find(aiplatform, name), "reading the endpoint")
        if endpoint is None:
            raise CloudTargetError(f"Vertex AI has no endpoint named {name}")
        started = time.perf_counter()
        response = self._google(
            lambda: endpoint.raw_predict(
                body=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
            ),
            "calling the endpoint",
        )
        return InvokeResult(
            status_code=int(response.status_code),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
            body=decode_body(response.content),
        )

    def delete(self, name: str, config: DeploymentConfig, credentials: SecretStr | None) -> None:
        aiplatform = self._sdk(config, credentials)
        endpoint = self._google(lambda: self._find(aiplatform, name), "reading the endpoint")
        if endpoint is None:
            return
        endpoint.undeploy_all()
        endpoint.delete()
        logger.info("Deleted Vertex AI endpoint %s (the uploaded models stay in the Model Registry)", name)

    def logs(
        self, name: str, config: DeploymentConfig, credentials: SecretStr | None, since: str | None, limit: int
    ) -> list[LogLine]:
        """The endpoint's prediction container output from Cloud Logging (``entries:list``, newest ``limit``)."""
        try:
            return self._log_lines(name, config, credentials, since, limit)
        except CloudTargetError:
            raise
        except Exception as exc:  # google-cloud-aiplatform / google.auth errors exist only once the SDK is imported
            raise CloudTargetError(f"Vertex AI could not read the logs of {name}: {exc}") from exc

    def _log_lines(
        self, name: str, config: DeploymentConfig, credentials: SecretStr | None, since: str | None, limit: int
    ) -> list[LogLine]:
        aiplatform = self._sdk(config, credentials)
        endpoint = self._google(lambda: self._find(aiplatform, name), "reading the endpoint")
        if endpoint is None:
            return []
        endpoint_id = str(endpoint.resource_name).rsplit("/", 1)[-1]
        start = since or iso_utc(datetime.now(UTC) - timedelta(seconds=LOG_LOOKBACK_SECONDS))
        google_creds = self._google(lambda: self._load_credentials(credentials), "loading the credentials")
        token = self._google(lambda: self._token_of(google_creds), "reading the logs")
        body = {
            "resourceNames": [f"projects/{config.gcp_project}"],
            "filter": f'resource.type="{LOG_RESOURCE}" AND resource.labels.endpoint_id="{endpoint_id}" '
            f'AND timestamp>="{start}"',
            "orderBy": "timestamp desc",
            "pageSize": limit,
        }
        answer = self._http.request("POST", LOGGING_URL, headers={"Authorization": f"Bearer {token}"}, json_body=body)
        if answer.status_code in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN):
            raise CloudCredentialsError(
                f"Cloud Logging refused the credentials ({answer.status_code}): the service account needs the "
                "Logs Viewer role (roles/logging.viewer)"
            )
        if answer.status_code >= HTTPStatus.BAD_REQUEST:
            raise CloudTargetError(f"Cloud Logging answered {answer.status_code}: {answer.body}")
        entries = (answer.body or {}).get("entries") or [] if isinstance(answer.body, dict) else []
        lines = []
        for entry in reversed(entries):  # asked newest first, so the limit keeps the latest lines
            text = entry.get("textPayload")
            if text is None:
                text = json.dumps(entry.get("jsonPayload") or {})
            labels = (entry.get("resource") or {}).get("labels") or {}
            lines.append(
                {
                    "replica": labels.get("deployed_model_id") or endpoint_id,
                    "at": iso_utc(entry["timestamp"]) if entry.get("timestamp") else None,
                    "text": str(text).rstrip("\n"),
                }
            )
        return lines
