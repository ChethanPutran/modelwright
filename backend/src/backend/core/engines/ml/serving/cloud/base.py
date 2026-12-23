"""The interface every managed cloud deployment target implements, and what they share.

A target pushes the model artifact (a Hub repository, or the platform's model server image in a registry the cloud
can pull), creates or updates an endpoint, reports its status, sends one request to it ('Try it') and deletes it.
Provider SDKs are imported inside the target, never at module import, so the platform runs without them; a target
whose SDK is missing reports itself unavailable with the package to install.

Credentials arrive as a ``SecretStr`` (the value of a project secret, resolved by the caller) or ``None`` (the
provider's own default chain where it has one). They are never logged and never put into error messages.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Protocol

from pydantic import BaseModel, SecretStr

from backend.core.engines.ml.serving.config import DeploymentConfig
from backend.core.engines.ml.serving.deploy import DeploymentError, build_image, push_image
from backend.core.engines.ml.serving.logs import LogLine

logger = logging.getLogger(__name__)

Report = Callable[[float | None, str], None]
HTTP_TIMEOUT_SECONDS = 60.0
POLL_INTERVAL_SECONDS = 15.0
SECONDS_PER_MINUTE = 60
SCORING_ROUTE = "/predict"  # the route every model server template has (server_text.py, server_graph.py)
HEALTH_ROUTE = "/health"
# Routes 'Try it' may ask for; container targets turn /generate and /fill-mask bodies into a /predict body.
TRY_ROUTES = ("/predict", "/generate", "/fill-mask")


LOG_LOOKBACK_SECONDS = 900  # how far back the first read of a cloud endpoint's log goes

class CloudTargetError(DeploymentError):
    """A cloud provider refused or failed a request (the message says what to do)."""


class CloudCredentialsError(CloudTargetError):
    """The target has no usable credentials."""


class CloudTargetUnavailableError(CloudTargetError):
    """The target's SDK is not installed in this environment."""


class CloudConfigError(ValueError):
    """The deployment settings are incomplete or invalid for the chosen target."""


class EndpointStatus(StrEnum):
    CREATING = "creating"
    UPDATING = "updating"
    READY = "ready"
    FAILED = "failed"
    DELETING = "deleting"
    MISSING = "missing"
    UNKNOWN = "unknown"


class EndpointState(BaseModel):
    """What a provider says about one endpoint."""

    name: str
    status: EndpointStatus
    url: str | None = None
    message: str = ""


class InvokeResult(BaseModel):
    """One answer of a deployed endpoint, in the shape of the 'Try it' response."""

    status_code: int
    elapsed_ms: float
    body: dict[str, Any] | str


class Availability(BaseModel):
    """Whether a target can be used here; ``reason`` says why not."""

    available: bool
    reason: str = ""


class HttpResponse(BaseModel):
    status_code: int
    body: Any = None


class HttpClient(Protocol):
    """What a REST target needs of HTTP; tests pass a fake."""

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        json_body: Any = None,
        timeout: float = HTTP_TIMEOUT_SECONDS,
    ) -> HttpResponse: ...


class UrllibHttpClient:
    """HTTPS only, to the fixed provider API hosts and the endpoint URLs they return.

    Not ``PoliteHttpClient``: that client is GET-only and built for scraping user-given URLs; these calls go to a
    provider's API (POST, PUT, DELETE with a bearer token), whose host is fixed by the target."""

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        json_body: Any = None,
        timeout: float = HTTP_TIMEOUT_SECONDS,
    ) -> HttpResponse:
        if not url.startswith("https://"):
            raise CloudTargetError(f"Refusing a non-HTTPS provider URL: {url}")
        data = json.dumps(json_body).encode() if json_body is not None else None
        request = urllib.request.Request(
            url, data=data, method=method, headers={"Content-Type": "application/json", **headers}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status, raw = response.status, response.read()
        except urllib.error.HTTPError as exc:  # the provider answered with an error: return it
            status, raw = exc.code, exc.read()
        except OSError as exc:
            raise CloudTargetError(f"{method} {url} failed: {exc}") from exc
        text = raw.decode(errors="replace")
        try:
            return HttpResponse(status_code=status, body=json.loads(text) if text else None)
        except ValueError:
            return HttpResponse(status_code=status, body=text)


def sdk_installed(module: str) -> bool:
    """True when ``module`` can be imported (checked without importing it)."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):  # a parent package is missing, or a broken install
        return False


def json_credentials(credentials: SecretStr, required: tuple[str, ...], label: str) -> dict[str, str]:
    """A JSON credentials secret as a dict with ``required`` keys; errors name keys, never values."""
    try:
        parsed = json.loads(credentials.get_secret_value())
    except ValueError:
        # from None: the decode error carries the secret's text
        raise CloudCredentialsError(
            f"The {label} credentials secret is not JSON; store an object with {', '.join(required)}"
        ) from None
    if not isinstance(parsed, dict):
        raise CloudCredentialsError(f"The {label} credentials secret must be a JSON object with {', '.join(required)}")
    missing = [key for key in required if not parsed.get(key)]
    if missing:
        raise CloudCredentialsError(f"The {label} credentials secret lacks {', '.join(missing)}")
    return {str(k): str(v) for k, v in parsed.items() if v is not None}


def as_predict_body(route: str, body: dict[str, Any]) -> dict[str, Any]:
    """A 'Try it' body for /generate or /fill-mask as the /predict body of the model server (server_text.py)."""
    if route == SCORING_ROUTE:
        return body
    if route == "/generate":
        rest = {k: v for k, v in body.items() if k != "prompt"}
        return {"inputs": body.get("prompt", ""), "parameters": rest}
    if route == "/fill-mask":
        rest = {k: v for k, v in body.items() if k != "text"}
        return {"inputs": body.get("text", ""), "parameters": rest}
    raise CloudConfigError(f"Route {route} cannot be called on a cloud endpoint ({', '.join(TRY_ROUTES)})")


def decode_body(raw: bytes | str) -> dict[str, Any] | str:
    text = raw.decode(errors="replace") if isinstance(raw, bytes) else raw
    try:
        parsed = json.loads(text)
    except ValueError:
        return text
    return parsed if isinstance(parsed, dict) else text


class CloudTarget(ABC):
    """One managed cloud deployment target. Subclasses set the class attributes and implement the four calls."""

    id: ClassVar[str]
    label: ClassVar[str]
    short_label: ClassVar[str]
    sdk_modules: ClassVar[tuple[str, ...]] = ()  # import names that must be installed
    pip_names: ClassVar[tuple[str, ...]] = ()  # what to install when they are not
    required_settings: ClassVar[tuple[str, ...]] = ()  # DeploymentConfig fields that must be non-empty
    default_instance_type: ClassVar[str]
    needs_credentials: ClassVar[bool] = False  # no default credential chain: a secret is required
    credentials_hint: ClassVar[str] = ""
    supports_logs: ClassVar[bool] = False  # implements logs() (the Live logs panel; ISS-0547)

    @classmethod
    def availability(cls) -> Availability:
        missing = [m for m in cls.sdk_modules if not sdk_installed(m)]
        if missing:
            return Availability(
                available=False, reason=f"Not installed: {', '.join(cls.pip_names)} (install on the API and workers)"
            )
        return Availability(available=True)

    def require_available(self) -> None:
        state = self.availability()
        if not state.available:
            raise CloudTargetUnavailableError(f"{self.label} is unavailable: {state.reason}")

    def validate(self, config: DeploymentConfig) -> None:
        """Raise CloudConfigError naming every missing setting."""
        missing = [name for name in self.required_settings if not str(getattr(config, name) or "").strip()]
        if missing:
            raise CloudConfigError(f"{self.label} needs {', '.join(missing)} in the deployment settings")
        if config.require_api_key:
            raise CloudConfigError(
                f"{self.label} endpoints are protected by the provider's own authentication; turn off "
                f"'Require an API key' for cloud targets"
            )

    def require_credentials(self, credentials: SecretStr | None) -> SecretStr:
        if credentials is None or not credentials.get_secret_value().strip():
            raise CloudCredentialsError(
                f"{self.label} needs credentials: store {self.credentials_hint} as a project secret allowed for the "
                f"deployment stage, and set 'Credentials' to secret://NAME"
            )
        return credentials

    def instance_type(self, config: DeploymentConfig) -> str:
        return config.cloud_instance_type or self.default_instance_type

    @staticmethod
    def endpoint_name(config: DeploymentConfig, deployment_id: str) -> str:
        return config.cloud_endpoint_name or f"mw-{deployment_id.replace('-', '')[:12]}"

    def check_model(self, model_path: str) -> None:
        """Raise CloudConfigError when the model cannot be served by this target."""
        if not Path(model_path).is_dir():
            raise CloudConfigError(f"Model directory not found: {model_path}")

    @abstractmethod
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
        """Put the model where the provider can read it; returns its reference (image or repository)."""

    @abstractmethod
    def create_or_update(
        self, name: str, artifact: str, config: DeploymentConfig, credentials: SecretStr | None
    ) -> EndpointState:
        """Create the endpoint, or point an existing one with this name at ``artifact``."""

    @abstractmethod
    def status(self, name: str, config: DeploymentConfig, credentials: SecretStr | None) -> EndpointState: ...

    @abstractmethod
    def invoke(
        self, name: str, config: DeploymentConfig, credentials: SecretStr | None, route: str, body: dict[str, Any]
    ) -> InvokeResult: ...

    @abstractmethod
    def delete(self, name: str, config: DeploymentConfig, credentials: SecretStr | None) -> None:
        """Delete the endpoint (a missing one is not an error)."""

    def logs(
        self, name: str, config: DeploymentConfig, credentials: SecretStr | None, since: str | None, limit: int
    ) -> list[LogLine]:
        """The model server's output: ``{"replica", "at", "text"}`` lines, oldest first, at most ``limit``. With a
        provider that keeps times, the lines at or after ``since`` (``iso_utc``; None: the last
        ``LOG_LOOKBACK_SECONDS``), otherwise its last ``limit`` lines. Only targets with ``supports_logs``."""
        raise CloudTargetError(f"{self.label} logs are not read here: see the provider's console")


Builder = Callable[..., tuple[str, Any, Path]]
Pusher = Callable[..., str]


class ContainerTarget(CloudTarget):
    """A target that runs the platform's model server image (SageMaker, Azure ML, Vertex AI)."""

    required_settings: ClassVar[tuple[str, ...]] = ("image_registry",)

    def __init__(self, builder: Builder | None = None, pusher: Pusher | None = None) -> None:
        self._builder = builder or build_image
        self._pusher = pusher or push_image

    def customize_context(self, context: Path) -> None:
        """Change the build context for the provider's serving contract (default: none)."""

    def registry_auth(self, config: DeploymentConfig, credentials: SecretStr | None) -> dict[str, str] | None:
        """Login for the push (None: Docker's stored login, ``docker login <registry>``)."""
        return None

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
        tag, image, _ = self._builder(
            model_path, deployment_id, context_root, report, should_stop, customize=self.customize_context
        )
        if should_stop():
            raise DeploymentError("Deployment stopped by the user after the image build")
        auth = self.registry_auth(config, credentials)
        return self._pusher(image, tag, config.image_registry, report, auth_config=auth)


def deploy_to_cloud(
    target: CloudTarget,
    config: DeploymentConfig,
    credentials: SecretStr | None,
    model_path: str,
    deployment_id: str,
    context_root: Path,
    report: Report,
    should_stop: Callable[[], bool] = lambda: False,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Push the artifact, create or update the endpoint and wait until it serves (or fails, or time is up)."""
    target.require_available()
    target.validate(config)
    target.check_model(model_path)
    name = target.endpoint_name(config, deployment_id)
    report(2, f"Deploying to {target.label} as endpoint {name}")
    artifact = target.push_artifact(model_path, deployment_id, context_root, config, credentials, report, should_stop)
    if should_stop():
        raise DeploymentError("Deployment stopped by the user before the endpoint was created")
    report(80, f"Creating or updating endpoint {name}")
    state = target.create_or_update(name, artifact, config, credentials)
    deadline = clock() + config.cloud_wait_minutes * SECONDS_PER_MINUTE
    while state.status not in (EndpointStatus.READY, EndpointStatus.FAILED):
        if should_stop():
            raise DeploymentError(
                f"Deployment stopped by the user while {name} was {state.status}; the provider may still create it: "
                f"delete it from the Deployments screen"
            )
        if clock() >= deadline:
            raise CloudTargetError(
                f"Endpoint {name} was still {state.status} after {config.cloud_wait_minutes} minutes; "
                f"check it in the {target.label} console or raise the wait time"
            )
        report(None, f"Endpoint {name}: {state.status}{f' ({state.message})' if state.message else ''}")
        sleep(POLL_INTERVAL_SECONDS)
        state = target.status(name, config, credentials)
    if state.status == EndpointStatus.FAILED:
        raise CloudTargetError(f"{target.label} endpoint {name} failed: {state.message or 'no reason given'}")
    logger.info("Deployed %s to %s as %s", deployment_id, target.id, name)
    return {
        "endpoint": state.url or f"{target.id}://{name}",
        "deployment_id": deployment_id,
        "target": target.id,
        "endpoint_name": name,
        "artifact": artifact,
        "status": state.status.value,
    }
