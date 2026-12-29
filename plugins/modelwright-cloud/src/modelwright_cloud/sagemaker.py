"""AWS SageMaker real-time endpoints running the platform's model server image from ECR (boto3, imported when used).

SageMaker starts a custom container as ``docker run <image> serve`` and expects ``GET /ping`` and
``POST /invocations`` on port 8080. ``customize_context`` adds a small ASGI shim as the image's entry point that maps
those onto the model server's ``/health`` and ``/predict`` (or the route named in the ``route=`` custom attribute),
so the same server templates serve everywhere. The push logs in to ECR with a token from ``get_authorization_token``.
Calls follow the boto3 API; they have not been run against a live AWS account here (ISS-0197).
"""

from __future__ import annotations

import base64
import json
import logging
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

from pydantic import SecretStr

from backend.core.engines.ml.serving.cloud.base import (
    LOG_LOOKBACK_SECONDS,
    TRY_ROUTES,
    Builder,
    CloudConfigError,
    CloudCredentialsError,
    CloudTargetError,
    ContainerTarget,
    EndpointState,
    EndpointStatus,
    InvokeResult,
    Pusher,
    decode_body,
    json_credentials,
)
from backend.core.engines.ml.serving.config import DeploymentConfig
from backend.core.engines.ml.serving.logs import LogLine, iso_utc

logger = logging.getLogger(__name__)

SAGEMAKER_PORT = 8080
LOG_GROUP_PREFIX = "/aws/sagemaker/Endpoints/"
MAX_LOG_PAGES = 10  # filter_log_events pages per read; the next poll continues from the newest line
VARIANT = "AllTraffic"
CREDENTIAL_KEYS = ("aws_access_key_id", "aws_secret_access_key")
STATES = {
    "Creating": EndpointStatus.CREATING,
    "Updating": EndpointStatus.UPDATING,
    "SystemUpdating": EndpointStatus.UPDATING,
    "RollingBack": EndpointStatus.UPDATING,
    "InService": EndpointStatus.READY,
    "Failed": EndpointStatus.FAILED,
    "Deleting": EndpointStatus.DELETING,
    "OutOfService": EndpointStatus.FAILED,
}
SHIM = '''"""SageMaker serving contract for the model server: GET /ping and POST /invocations on port 8080."""
import os

import uvicorn

from server import app as inner

ROUTES = {"/predict", "/generate", "/fill-mask", "/info"}


def _route(headers):
    attributes = dict(headers).get(b"x-amzn-sagemaker-custom-attributes", b"").decode()
    pairs = dict(part.strip().split("=", 1) for part in attributes.split(",") if "=" in part)
    route = pairs.get("route", "/predict")
    return route if route in ROUTES else "/predict"


async def app(scope, receive, send):
    if scope["type"] == "http":
        if scope["path"] == "/ping":
            scope = dict(scope, path="/health", raw_path=b"/health")
        elif scope["path"] == "/invocations":
            route = _route(scope["headers"])
            scope = dict(scope, path=route, raw_path=route.encode())
    await inner(scope, receive, send)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("SAGEMAKER_BIND_TO_PORT", "8080")))
'''
DOCKERFILE_SUFFIX = f"""
COPY sagemaker_serve.py /app/
EXPOSE {SAGEMAKER_PORT}
HEALTHCHECK NONE
ENTRYPOINT ["python", "/app/sagemaker_serve.py"]
"""
SessionFactory = Callable[[str, dict[str, str] | None], Any]


def boto3_session(region: str, keys: dict[str, str] | None) -> Any:
    """A boto3 session for ``region``: the secret's keys, or boto3's default chain when there is no secret."""
    import boto3

    if keys is None:
        return boto3.session.Session(region_name=region)
    return boto3.session.Session(
        region_name=region,
        aws_access_key_id=keys["aws_access_key_id"],
        aws_secret_access_key=keys["aws_secret_access_key"],
        aws_session_token=keys.get("aws_session_token") or None,
    )


def _error_code(exc: Exception) -> str:
    """The AWS error code of a botocore ClientError (fakes set ``response`` the same way)."""
    response = getattr(exc, "response", None) or {}
    return str((response.get("Error") or {}).get("Code") or "")


def _is_missing_credentials(exc: Exception) -> bool:
    return type(exc).__name__ in ("NoCredentialsError", "PartialCredentialsError") or _error_code(exc) in (
        "UnrecognizedClientException",
        "InvalidClientTokenId",
        "ExpiredTokenException",
    )


class SageMakerTarget(ContainerTarget):
    id: ClassVar[str] = "aws_sagemaker"
    label: ClassVar[str] = "AWS SageMaker"
    short_label: ClassVar[str] = "SageMaker"
    sdk_modules: ClassVar[tuple[str, ...]] = ("boto3",)
    pip_names: ClassVar[tuple[str, ...]] = ("boto3",)
    required_settings: ClassVar[tuple[str, ...]] = ("image_registry", "cloud_region", "sagemaker_role_arn")
    default_instance_type: ClassVar[str] = "ml.m5.large"
    credentials_hint: ClassVar[str] = 'JSON {"aws_access_key_id", "aws_secret_access_key"[, "aws_session_token"]}'
    supports_logs: ClassVar[bool] = True

    def __init__(
        self,
        builder: Builder | None = None,
        pusher: Pusher | None = None,
        session_factory: SessionFactory | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        super().__init__(builder, pusher)
        self._session_factory = session_factory or boto3_session
        self._clock = clock

    def _client(self, service: str, config: DeploymentConfig, credentials: SecretStr | None) -> Any:
        keys = json_credentials(credentials, CREDENTIAL_KEYS, self.label) if credentials is not None else None
        return self._session_factory(config.cloud_region, keys).client(service)

    def _aws(self, call: Callable[[], Any], what: str) -> Any:
        """Run one AWS call, turning credential failures into CloudCredentialsError."""
        try:
            return call()
        except Exception as exc:  # botocore's exception classes exist only once boto3 is imported
            if _is_missing_credentials(exc):
                raise CloudCredentialsError(
                    f"AWS refused the credentials for {what}: set 'Credentials' to secret://NAME holding "
                    f"{self.credentials_hint}, or configure boto3's default chain on the API and workers"
                ) from exc
            raise

    def logs(
        self, name: str, config: DeploymentConfig, credentials: SecretStr | None, since: str | None, limit: int
    ) -> list[LogLine]:
        """CloudWatch Logs of the endpoint (``/aws/sagemaker/Endpoints/<name>``, a stream per variant and instance)."""
        try:
            return self._log_lines(self._client("logs", config, credentials), name, since, limit)
        except CloudTargetError:
            raise
        except Exception as exc:  # botocore: a bad region or endpoint, a refused call
            raise CloudTargetError(f"CloudWatch could not read the logs of {name}: {exc}") from exc

    def _log_lines(self, client: Any, name: str, since: str | None, limit: int) -> list[LogLine]:
        start = (
            int(datetime.fromisoformat(since).timestamp() * 1000)
            if since
            else int((time.time() - LOG_LOOKBACK_SECONDS) * 1000)
        )
        query: dict[str, Any] = {"logGroupName": f"{LOG_GROUP_PREFIX}{name}", "startTime": start}
        events: list[dict[str, Any]] = []
        for _ in range(MAX_LOG_PAGES):
            try:
                page = self._aws(lambda: client.filter_log_events(**query), "reading the endpoint's logs")
            except CloudCredentialsError:
                raise
            except Exception as exc:  # botocore ClientError: no log group until the endpoint has written
                if _error_code(exc) == "ResourceNotFoundException":
                    return []
                raise
            events.extend(page.get("events") or [])
            token = page.get("nextToken")
            if not token or len(events) >= limit:
                break
            query["nextToken"] = token
        return [
            {
                "replica": event.get("logStreamName"),
                "at": iso_utc(event["timestamp"]),
                "text": str(event.get("message") or "").rstrip("\n"),
            }
            for event in events[-limit:]
            if "timestamp" in event
        ]

    def customize_context(self, context: Path) -> None:
        shim = context / "sagemaker_serve.py"
        shim.write_text(SHIM, encoding="utf-8")
        shim.chmod(0o644)
        dockerfile = context / "Dockerfile"
        dockerfile.write_text(dockerfile.read_text(encoding="utf-8") + DOCKERFILE_SUFFIX, encoding="utf-8")

    def registry_auth(self, config: DeploymentConfig, credentials: SecretStr | None) -> dict[str, str] | None:
        ecr = self._client("ecr", config, credentials)
        answer = self._aws(ecr.get_authorization_token, "the ECR login")
        token = answer["authorizationData"][0]["authorizationToken"]
        username, _, password = base64.b64decode(token).decode().partition(":")
        return {"username": username, "password": password}

    def create_or_update(
        self, name: str, artifact: str, config: DeploymentConfig, credentials: SecretStr | None
    ) -> EndpointState:
        sm = self._client("sagemaker", config, credentials)
        # Models and endpoint configs are immutable: each deployment makes new ones and points the endpoint at them.
        version = f"{name}-{int(self._clock())}"
        self._aws(
            lambda: sm.create_model(
                ModelName=version,
                ExecutionRoleArn=config.sagemaker_role_arn,
                PrimaryContainer={"Image": artifact},
            ),
            "creating the model",
        )
        sm.create_endpoint_config(
            EndpointConfigName=version,
            ProductionVariants=[
                {
                    "VariantName": VARIANT,
                    "ModelName": version,
                    "InstanceType": self.instance_type(config),
                    "InitialInstanceCount": config.replicas,
                }
            ],
        )
        if self.status(name, config, credentials).status == EndpointStatus.MISSING:
            sm.create_endpoint(EndpointName=name, EndpointConfigName=version)
            return EndpointState(name=name, status=EndpointStatus.CREATING)
        sm.update_endpoint(EndpointName=name, EndpointConfigName=version)
        return EndpointState(name=name, status=EndpointStatus.UPDATING)

    def status(self, name: str, config: DeploymentConfig, credentials: SecretStr | None) -> EndpointState:
        sm = self._client("sagemaker", config, credentials)
        try:
            answer = self._aws(lambda: sm.describe_endpoint(EndpointName=name), "reading the endpoint")
        except CloudCredentialsError:
            raise
        except Exception as exc:  # botocore ClientError: ValidationException means there is no such endpoint
            if _error_code(exc) == "ValidationException":
                return EndpointState(name=name, status=EndpointStatus.MISSING)
            raise CloudTargetError(f"SageMaker could not describe endpoint {name}: {exc}") from exc
        return EndpointState(
            name=name,
            status=STATES.get(str(answer.get("EndpointStatus")), EndpointStatus.UNKNOWN),
            url=f"https://runtime.sagemaker.{config.cloud_region}.amazonaws.com/endpoints/{name}/invocations",
            message=str(answer.get("FailureReason") or ""),
        )

    def invoke(
        self, name: str, config: DeploymentConfig, credentials: SecretStr | None, route: str, body: dict[str, Any]
    ) -> InvokeResult:
        if route not in TRY_ROUTES:
            raise CloudConfigError(f"Route {route} cannot be called on a cloud endpoint ({', '.join(TRY_ROUTES)})")
        runtime = self._client("sagemaker-runtime", config, credentials)
        started = time.perf_counter()
        try:
            answer = self._aws(
                lambda: runtime.invoke_endpoint(
                    EndpointName=name,
                    ContentType="application/json",
                    Accept="application/json",
                    CustomAttributes=f"route={route}",  # the image's shim dispatches on it
                    Body=json.dumps(body).encode(),
                ),
                "calling the endpoint",
            )
        except CloudCredentialsError:
            raise
        except Exception as exc:  # ModelError carries the container's own status and message
            response = getattr(exc, "response", None) or {}
            status = int(response.get("OriginalStatusCode") or 0)
            if status:
                return InvokeResult(
                    status_code=status,
                    elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
                    body=decode_body(str(response.get("OriginalMessage") or "")),
                )
            raise CloudTargetError(f"SageMaker could not call endpoint {name}: {exc}") from exc
        raw = answer["Body"].read()
        return InvokeResult(
            status_code=int((answer.get("ResponseMetadata") or {}).get("HTTPStatusCode") or 200),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
            body=decode_body(raw),
        )

    def delete(self, name: str, config: DeploymentConfig, credentials: SecretStr | None) -> None:
        sm = self._client("sagemaker", config, credentials)
        try:
            self._aws(lambda: sm.delete_endpoint(EndpointName=name), "deleting the endpoint")
        except CloudCredentialsError:
            raise
        except Exception as exc:  # ValidationException: already gone
            if _error_code(exc) != "ValidationException":
                raise CloudTargetError(f"SageMaker could not delete endpoint {name}: {exc}") from exc
        logger.info("Deleted SageMaker endpoint %s (its models and endpoint configs are kept)", name)
