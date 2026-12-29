
"""Deployment stage settings (the source of defaults and limits) and the targets that are listed but not built."""

import re
from typing import Any, Literal

from pydantic import ConfigDict, Field, field_validator

from backend.core.engines.ml.hub import HubTokenMixin

SECRET_REFERENCE = re.compile(r"^secret://[A-Z][A-Z0-9_]*$")  # tenancy/secrets/runtime.py REFERENCE_PREFIX + NAME
# The strictest provider rule (Azure ML, Hugging Face: 32 characters), so one name fits every target.
ENDPOINT_NAME = re.compile(r"^[a-z]([a-z0-9-]{0,30}[a-z0-9])?$")


class DeploymentConfig(HubTokenMixin):
    """Model deployment configuration model"""

    # A credential pasted into cloud_credentials must not come back in a validation error (or a 422 response).
    model_config = ConfigDict(hide_input_in_errors=True)
    serving_framework: str = Field(default="docker", description="docker (FastAPI model server container), or a plugin's runtime (vllm)")
    serving_max_length: int = Field(
        default=0, ge=0, le=1_000_000, description="Longest prompt and answer together, in tokens; 0 = what the model allows"
    )
    serving_gpu_share: float = Field(
        default=0.9, ge=0.05, le=0.98, description="Share of each GPU's memory the server takes for the model and its cache"
    )
    serving_dtype: Literal["auto", "bfloat16", "float16", "float32"] = Field(
        default="auto", description="Number format the weights are loaded in; auto = as they were saved"
    )
    replicas: int = Field(default=1, ge=1, le=8, description="Containers to run")
    host_port: int | None = Field(default=None, ge=1024, le=65535, description="First host port (default: any free port)")
    memory_limit: str = Field(default="2g", description="Container memory limit")
    cpus: float = Field(default=2.0, gt=0, le=64, description="CPUs per container")
    bind_address: Literal["127.0.0.1", "0.0.0.0"] = Field(
        default="127.0.0.1", description="Host address the container port binds to: this machine only, or every interface"
    )
    require_api_key: bool = Field(
        default=False, description="Require an API key (X-API-Key or bearer) on every route but /health"
    )
    gpu: bool = Field(
        default=False, description="Serve on NVIDIA GPUs (not scikit-learn, ONNX or int8 models; needs the NVIDIA container runtime or device plugin)"
    )
    gpu_count: int = Field(default=1, ge=1, le=8, description="GPUs per replica")
    gpu_device_ids: str = Field(
        default="", pattern=r"^(\d+(,\d+)*)?$", description="Pin the replicas to these host GPUs, e.g. 0,2 (Docker only); empty = any"
    )
    rate_limit_per_minute: int = Field(
        default=0, ge=0, le=100_000, description="Requests a minute per API key (per client address without keys); 0 = off"
    )
    rate_limit_burst: int = Field(default=20, ge=1, le=10_000, description="Requests allowed at once before the rate applies")
    max_concurrent: int = Field(default=0, ge=0, le=1_000, description="Requests running at once per replica; 0 = off")
    queue_limit: int = Field(
        default=32, ge=0, le=10_000, description="Requests waiting beyond max_concurrent; more are answered 503"
    )
    request_timeout_s: int = Field(default=60, ge=1, le=3_600, description="Seconds before a request is answered 504")
    max_body_mb: int = Field(default=10, ge=1, le=512, description="Largest request body in MB; larger is answered 413")
    cors_origins: list[str] = Field(
        default_factory=list, description="Browser origins allowed to call the endpoint ('*' = any); empty = no CORS headers"
    )
    store_inputs: bool = Field(
        default=False, description="Keep a sample of the requests (their bodies) to look at or test with later"
    )
    store_inputs_sample_rate: float = Field(default=0.1, ge=0.0, le=1.0, description="Share of requests kept")
    store_inputs_retention_days: int = Field(default=30, ge=1, le=365, description="Days the kept requests are stored")
    deployment_target: str = Field(
        default="local",
        description="local (this machine's Docker), kubernetes, or a cloud target (cloud/registry.py CLOUD_TARGETS)",
    )
    k8s_namespace: str = Field(default="default", description="Kubernetes namespace for the Deployment and Service")
    k8s_service_type: Literal["ClusterIP", "NodePort", "LoadBalancer"] = Field(
        default="ClusterIP", description="How the Service is exposed"
    )
    image_registry: str = Field(
        default="", description="Push the image here (e.g. ghcr.io/org); empty = the cluster uses the local image"
    )
    k8s_apply: bool = Field(default=False, description="Run kubectl apply; otherwise only write the manifests")
    kube_context: str = Field(default="", description="kubectl context (empty = current)")
    cloud_credentials: str = Field(
        default="",
        description="secret://NAME of a project secret with the provider credentials (never the value itself); "
        "empty = the provider's default credential chain (not for Hugging Face)",
    )
    cloud_region: str = Field(default="", description="Region (AWS, Hugging Face) or location (Vertex AI)")
    cloud_instance_type: str = Field(default="", description="Instance or machine type (empty = the target's default)")
    cloud_endpoint_name: str = Field(
        default="", description="Endpoint name: lower case letters, digits, '-', up to 32 (empty = mw-<deployment id>)"
    )
    cloud_wait_minutes: int = Field(default=30, ge=1, le=120, description="How long to wait for the endpoint to serve")
    hf_namespace: str = Field(default="", description="Hugging Face user or organization that owns the endpoint")
    hf_vendor: Literal["aws", "azure", "gcp"] = Field(default="aws", description="Cloud the Hugging Face endpoint runs on")
    sagemaker_role_arn: str = Field(default="", description="IAM role SageMaker assumes to pull the image")
    gcp_project: str = Field(default="", description="Google Cloud project id")
    azure_subscription_id: str = Field(default="", description="Azure subscription id")
    azure_resource_group: str = Field(default="", description="Azure resource group of the workspace")
    azure_workspace: str = Field(default="", description="Azure Machine Learning workspace name")
    additional_params: dict[str, Any] = Field(default_factory=dict, description="Additional parameters for model deployment")
    model_path: str = Field(default="")
    deployment_id: str | None = Field(default=None)
    endpoint: str | None = Field(default=None)
    status_info: dict[str, Any] = Field(default_factory=dict)

    @field_validator("cloud_credentials")
    @classmethod
    def _secret_reference_only(cls, value: str) -> str:
        value = value.strip()
        if value and not SECRET_REFERENCE.match(value):
            # The value is not echoed: it may be a pasted credential.
            raise ValueError(
                "cloud_credentials must be a secret reference (secret://NAME); store the credentials on the "
                "Secrets screen instead of in the pipeline"
            )
        return value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _origins_from_text(cls, value: Any) -> Any:
        """The builder sends one line of comma-separated origins; the API takes a list."""
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @field_validator("cloud_endpoint_name")
    @classmethod
    def _endpoint_name(cls, value: str) -> str:
        value = value.strip()
        if value and not ENDPOINT_NAME.match(value):
            raise ValueError(f"Endpoint name {value!r} must be lower case letters, digits and '-', up to 32 characters")
        return value


POLICY_FIELDS = (
    "rate_limit_per_minute", "rate_limit_burst", "max_concurrent", "queue_limit", "request_timeout_s", "max_body_mb",
    "cors_origins", "store_inputs", "store_inputs_sample_rate",
)


# What can change on a running deployment (PATCH /deployments/{id}/policy, ISS-0552): the policy and the retention.
EDITABLE_POLICY_FIELDS = (*POLICY_FIELDS, "store_inputs_retention_days")


def serving_policy(config: DeploymentConfig) -> dict[str, Any]:
    """The limits a model server enforces (``metrics.py`` Policy), from the deployment's settings."""
    return {"require_key": config.require_api_key, **{name: getattr(config, name) for name in POLICY_FIELDS}}


# Listed in the UI so the roadmap is visible; not implemented. The cloud targets are in cloud/registry.py.
PLANNED_TARGETS = {
    "edge": "Edge device",
    "cloud": "Cloud",
}
