"""The Settings screen's content (``GET /settings/catalog``): the platform configuration that takes effect.

Every entry is a value the code reads from ``backend/.env`` (``core/platform/config.py``), shown with the variable that
sets it; changing one means editing ``.env`` and restarting the API. The few in ``runtime_settings.py`` are ``editable``:
an admin changes them from the screen (``PATCH /settings/runtime``) within the limits given here. Secrets are reported as
set or not set, never shown, and credentials inside URLs are masked. Settings that nothing reads are not listed (ISS-0060).
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.core.platform import runtime_settings
from backend.core.platform.config import Settings, settings

FieldType = Literal["text", "number", "boolean", "path", "list", "secret", "choice"]
# Input step of an editable setting that is not a whole number (requests per second).
STEP_FRACTION = 0.1

_URL_CREDENTIALS = re.compile(r"(?P<scheme>[a-zA-Z][a-zA-Z0-9+.-]*://)[^/@\s]+@")


def mask_url_credentials(value: str) -> str:
    """Hide the user:password part of URLs (redis://:secret@host, postgresql://user:pw@host)."""
    return _URL_CREDENTIALS.sub(r"\g<scheme>***@", value)


def storage_locations(cfg: Settings = settings) -> dict[str, str]:
    """Where runs read and write, as resolved from backend/.env (RUNTIME_PATH and friends)."""
    return {
        "runtime": str(cfg.RUNTIME_PATH),
        "data": str(cfg.DATA_STORAGE_PATH),
        "models": str(cfg.MODEL_STORAGE_PATH),
        "temp": str(cfg.TEMP_PATH),
        "logs": str(cfg.LOG_PATH),
    }


class SettingOption(BaseModel):
    value: str
    label: str


class SettingField(BaseModel):
    key: str = Field(..., description="The environment variable that sets it")
    label: str
    type: FieldType
    value: Any = Field(None, description="The effective value; for a secret, whether it is set")
    help: str = ""
    options: list[SettingOption] = Field(default_factory=list, description="For a choice: the values it may take")
    editable: bool = Field(default=False, description="Whether an admin may change it here (PATCH /settings/runtime)")
    min: float | None = Field(default=None, description="For an editable number: the lowest value accepted")
    max: float | None = Field(default=None, description="For an editable number: the highest value accepted")
    step: float | None = Field(default=None, description="For an editable number: 1 for whole numbers")
    requires_restart: bool = Field(default=False, description="For an editable setting: a change applies after a restart")
    overridden: bool = Field(default=False, description="The value was saved from the Settings screen and overrides .env")
    pending: Any = Field(
        default=None, description="For a setting applied after a restart: the saved value waiting for that restart"
    )


class SettingGroup(BaseModel):
    title: str
    description: str = ""
    fields: list[SettingField]


class SettingSection(BaseModel):
    id: str
    label: str
    icon: str = Field(..., description="Icon key the UI maps to a picture")
    description: str = ""
    groups: list[SettingGroup]


def _field(
    cfg: Settings, key: str, label: str, type_: FieldType, help_: str = "", options: list[SettingOption] | None = None
) -> SettingField:
    raw = getattr(cfg, key)
    if type_ == "secret":
        value: Any = bool(raw)
    elif type_ == "list":
        value = [str(v) for v in raw]
    elif type_ == "path":
        value = str(raw)
    elif isinstance(raw, str):
        value = mask_url_credentials(raw)
    elif hasattr(raw, "value"):  # enums
        value = raw.value
    else:
        value = raw
    field = SettingField(key=key, label=label, type=type_, value=value, help=help_, options=options or [])
    if key in runtime_settings.EDITABLE_KEYS:
        field.editable = True
        field.min, field.max = runtime_settings.limits(key)
        field.step = 1 if isinstance(raw, int) else STEP_FRACTION
        field.requires_restart = key in runtime_settings.RESTART_REQUIRED_KEYS
        field.overridden = runtime_settings.is_overridden(cfg, key)
        field.pending = runtime_settings.pending_value(cfg, key)
    return field


def settings_catalog(cfg: Settings = settings) -> list[SettingSection]:
    """The effective configuration, grouped for the Settings screen."""

    def f(
        key: str, label: str, type_: FieldType, help_: str = "", options: list[SettingOption] | None = None
    ) -> SettingField:
        return _field(cfg, key, label, type_, help_, options)

    return [
        SettingSection(
            id="general",
            label="General",
            icon="general",
            groups=[
                SettingGroup(
                    title="Application",
                    fields=[
                        f("APP_NAME", "Application name", "text", "Shown in the API title and logs."),
                        f("ENVIRONMENT", "Environment", "text"),
                        f("DEBUG", "Debug mode", "boolean", "More logging and SQL echo."),
                        f(
                            "SEED_DEMO_ON_FIRST_START",
                            "Demo data on first start",
                            "boolean",
                            "Fill an empty database with the demo project (python -m backend.seed) when the API starts.",
                        ),
                    ],
                ),
            ],
        ),
        SettingSection(
            id="execution",
            label="Compute",
            icon="execution",
            groups=[
                SettingGroup(
                    title="Pipelines",
                    description="How pipeline steps are run.",
                    fields=[
                        f(
                            "ORCHESTRATION_BACKEND",
                            "Run steps on",
                            "choice",
                            "Shared workers let several machines take steps from one queue; compute units (D23) "
                            "need shared workers.",
                            [
                                SettingOption(value="local", label="This machine (worker pool in the app)"),
                                SettingOption(value="shared_memory", label="Shared workers (Redis queue)"),
                                SettingOption(value="ray", label="Ray cluster (needs the ray package)"),
                            ],
                        ),
                        f(
                            "PIPELINE_WORKERS",
                            "Parallel steps",
                            "number",
                            "Workers of the local job pool; a change resizes it at once (steps are not capped by it, "
                            "ISS-0194).",
                        ),
                        f(
                            "COMPUTE_IDLE_GPU_TAKES_CPU",
                            "Idle GPU units take CPU steps",
                            "boolean",
                            "A GPU unit with nothing to do may run a CPU step while no GPU step waits.",
                        ),
                        f("REDIS_URL", "Redis", "text", "Used by shared_memory mode."),
                        f("SHARED_MEMORY_LEASE_SECONDS", "Worker lease (s)", "number"),
                        f("SHARED_MEMORY_NODE_TIMEOUT_SECONDS", "Step timeout (s)", "number", "0 means no limit."),
                    ],
                ),
                SettingGroup(
                    title="Cost tracking",
                    description="The Compute screen prices GPU-hours of steps with these values.",
                    fields=[
                        f("COMPUTE_GPU_HOUR_RATE", "Price per GPU-hour", "number", "0 means no rate (costs show 0)."),
                        f("COMPUTE_CURRENCY", "Currency", "text", "ISO 4217 code, e.g. USD or EUR."),
                        f("COMPUTE_MONTHLY_BUDGET", "Monthly budget", "number", "0 means no budget."),
                        f(
                            "COMPUTE_MACHINE_RATES",
                            "Machine rates",
                            "list",
                            "machine_id=price per GPU-hour; other machines use the price above.",
                        ),
                        f(
                            "COMPUTE_REQUIRE_REGISTRATION",
                            "Require machine registration",
                            "boolean",
                            "Shared workers must join with a token; results of unregistered machines are refused.",
                        ),
                    ],
                ),
                SettingGroup(
                    title="Quotas and recovery",
                    description="Limits per project (a project can override them from Compute) and what happens when a "
                    "step cannot start or its worker dies.",
                    fields=[
                        f("COMPUTE_QUOTA_MAX_CONCURRENT_STEPS", "Concurrent steps per project", "number", "0 means no limit."),
                        f("COMPUTE_QUOTA_GPU_HOURS_MONTH", "GPU-hours per project and month", "number", "0 means no limit."),
                        f("COMPUTE_QUOTA_MEMORY_GB", "Reserved memory per project (GB)", "number", "0 means no limit."),
                        f(
                            "COMPUTE_FAIR_SHARE_HOURS",
                            "Fair-share window (hours)",
                            "number",
                            "Waiting steps of the project that used the least compute in this window go first; 0 orders "
                            "them by priority and age only.",
                        ),
                        f(
                            "COMPUTE_ENFORCE_BUDGET",
                            "Enforce the monthly budget",
                            "boolean",
                            "Refuse new GPU steps once the month's cost reaches the budget.",
                        ),
                        f(
                            "COMPUTE_PREEMPTION",
                            "Preempt lower-priority steps",
                            "boolean",
                            "A higher-priority step that cannot start stops a lower-priority one, which is queued again.",
                        ),
                        f(
                            "COMPUTE_PREEMPTION_GRACE_SECONDS",
                            "Preemption grace (seconds)",
                            "number",
                            "Time a preempted training step gets to save a checkpoint and end before it is cancelled. "
                            "0 cancels it at once.",
                        ),
                        f(
                            "COMPUTE_CRASH_RESUME_MAX_ATTEMPTS",
                            "Crash resume attempts",
                            "number",
                            "Times a step whose worker died is queued again, resuming from its latest checkpoint. "
                            "0 means no limit and no resume.",
                        ),
                        f("COMPUTE_RAY_ADDRESS", "Ray address", "text", "For ORCHESTRATION_BACKEND=ray."),
                        f("COMPUTE_CLOUD_SSH_KEY_PATH", "Cloud GPU SSH key file", "path", "Private key used to start workers on provisioned GPU machines."),
                        f("COMPUTE_CLOUD_SSH_USER", "Cloud GPU SSH user", "text"),
                        f("COMPUTE_LAMBDA_API_KEY", "Lambda Cloud API key", "secret"),
                        f(
                            "COMPUTE_LAMBDA_SSH_KEY_NAME",
                            "Lambda SSH key name",
                            "text",
                            "Name of the SSH key registered at Lambda whose private key is the cloud GPU SSH key file.",
                        ),
                        f("COMPUTE_LAMBDA_API_URL", "Lambda Cloud API", "text"),
                        f("COMPUTE_RUNPOD_API_KEY", "RunPod API key", "secret"),
                        f("COMPUTE_RUNPOD_API_URL", "RunPod API", "text"),
                        f("COMPUTE_RUNPOD_CLOUD", "RunPod cloud", "text", "SECURE or COMMUNITY."),
                        f("COMPUTE_RUNPOD_DISK_GB", "RunPod container disk (GB)", "number"),
                        f(
                            "COMPUTE_WORKER_PACKAGE",
                            "Worker package",
                            "text",
                            "pip requirement a new machine installs to run a worker without the repository "
                            "(a wheel URL from `uv build --wheel`, or a package index name).",
                        ),
                        f(
                            "COMPUTE_WORKER_REDIS_URL",
                            "Redis address for new machines",
                            "text",
                            "The REDIS_URL a machine you register joins with, when it reaches Redis by another "
                            "address than this server (empty = REDIS_URL).",
                        ),
                        f(
                            "COMPUTE_WORKER_IMAGE",
                            "Worker image",
                            "text",
                            "Image a node's docker runtime runs per worker (backend/Dockerfile, TORCH_EXTRA=cu for GPUs); "
                            "empty = no docker runtime.",
                        ),
                        f("COMPUTE_DOCKER_NETWORK", "Worker container network", "text", "host lets workers reach Redis."),
                        f(
                            "COMPUTE_ENVIRONMENT_PYTHONS",
                            "Environment interpreters",
                            "list",
                            "environment=python of a venv, for engines with their own dependencies (process runtime).",
                        ),
                        f(
                            "COMPUTE_ENVIRONMENT_IMAGES",
                            "Environment images",
                            "list",
                            "environment=image, for engines with their own dependencies (docker runtime).",
                        ),
                        f(
                            "SPARK_MASTER_URL",
                            "Spark cluster",
                            "text",
                            "Where the Spark plugin (modelwright-spark) runs its jobs: spark://host:7077, yarn or "
                            "k8s://...; empty = a local Spark inside the worker.",
                        ),
                        f(
                            "COMPUTE_KUBERNETES_CONTEXT",
                            "Kubernetes context",
                            "text",
                            "kubeconfig context of the cluster a kubernetes node runs its worker pods in; empty = the "
                            "in-cluster service account, else the current context.",
                        ),
                        f("COMPUTE_KUBERNETES_NAMESPACE", "Kubernetes namespace", "text", "Namespace of the worker pods."),
                        f(
                            "COMPUTE_KUBERNETES_DRAIN_SECONDS",
                            "Kubernetes drain time (s)",
                            "number",
                            "How long a stopping worker pod may finish its step before it is killed.",
                        ),
                        f("COMPUTE_KUBERNETES_PULL_SECRET", "Kubernetes image pull secret", "text"),
                        f(
                            "SPARK_CONF",
                            "Spark settings",
                            "list",
                            "spark.key=value entries passed to every Spark job (modelwright-spark plugin).",
                        ),
                    ],
                ),
            ],
        ),
        SettingSection(
            id="storage",
            label="Storage",
            icon="storage",
            groups=[
                SettingGroup(
                    title="Folders",
                    description="Where runs read and write. Relative values are resolved under the runtime folder.",
                    fields=[
                        f("RUNTIME_PATH", "Runtime folder", "path"),
                        f("DATA_STORAGE_PATH", "Data", "path"),
                        f("MODEL_STORAGE_PATH", "Models", "path"),
                        f("TEMP_PATH", "Temporary files", "path"),
                        f("LOG_PATH", "Logs", "path"),
                    ],
                ),
                SettingGroup(
                    title="Run history and artifacts",
                    fields=[
                        f("RUN_STORE_URL", "Run history database", "text", "Empty means SQLite at var/runs.db."),
                        f(
                            "ARTIFACT_STORE",
                            "Artifact store",
                            "text",
                            "local keeps files; s3 also uploads step outputs.",
                        ),
                        f("S3_ENDPOINT_URL", "S3 endpoint", "text", "Empty means AWS S3."),
                        f("S3_BUCKET", "S3 bucket", "text"),
                        f("S3_REGION", "S3 region", "text"),
                        f("S3_ACCESS_KEY_ID", "S3 access key", "secret"),
                        f("S3_SECRET_ACCESS_KEY", "S3 secret key", "secret"),
                    ],
                ),
                SettingGroup(
                    title="Inputs and uploads",
                    fields=[
                        f("MAX_UPLOAD_MB", "Upload limit (MB)", "number", "Checked from the next upload."),
                        f(
                            "SCRAPER_MAX_REQUESTS_PER_SECOND",
                            "Scraper rate ceiling (requests/s)",
                            "number",
                            "Each scraper is held to it, whatever its run asks for; applies from the next run "
                            "(shared workers: after they restart).",
                        ),
                        f(
                            "INPUT_PATH_ROOTS",
                            "Extra input folders",
                            "list",
                            "Folders stage inputs may read besides the runtime folder.",
                        ),
                        f("INPUT_PATH_CHECK", "Check input paths", "boolean"),
                        f(
                            "SCRAPER_ALLOW_PRIVATE_NETWORKS",
                            "Scrapers may reach private networks",
                            "boolean",
                            "Off blocks scrapers from local and private addresses.",
                        ),
                        f(
                            "DATA_GENERATION_LLM_URLS",
                            "Private model servers for data generators",
                            "list",
                            "Base URLs on private networks that LLM data generators may call; public HTTPS needs none.",
                        ),
                    ],
                ),
            ],
        ),
        SettingSection(
            id="security",
            label="Access",
            icon="security",
            groups=[
                SettingGroup(
                    title="Sign-in",
                    description="With no API tokens and no OIDC issuer, the platform runs without sign-in.",
                    fields=[
                        f("API_TOKENS", "Bootstrap admin tokens", "secret"),
                        f("OIDC_ISSUER", "OIDC issuer", "text"),
                        f("OIDC_CLIENT_ID", "OIDC client id", "text"),
                        f("OIDC_AUDIENCE", "OIDC audience", "text"),
                        f("OIDC_SCOPES", "OIDC scopes", "text"),
                        f("OIDC_ROLE_CLAIM", "Role claim", "text"),
                        f("OIDC_DEFAULT_ROLE", "Default role", "text"),
                    ],
                ),
                SettingGroup(
                    title="Secrets and audit",
                    fields=[
                        f("SECRETS_KEY", "Secrets encryption key", "secret", "Empty means a key file under var/keys."),
                        f("SECRET_ROTATION_DAYS", "Rotate secrets every (days)", "number", "0 means no policy."),
                        f("AUDIT_RETENTION_DAYS", "Keep audit events (days)", "number"),
                    ],
                ),
                SettingGroup(
                    title="Browser access",
                    fields=[f("CORS_ORIGINS", "Allowed origins", "list")],
                ),
            ],
        ),
        SettingSection(
            id="deployment",
            label="Deploy",
            icon="deployment",
            groups=[
                SettingGroup(
                    title="Model containers",
                    fields=[
                        f(
                            "DEPLOY_RUNNER_URL",
                            "Deploy runner",
                            "text",
                            "Empty means the API uses the local Docker socket.",
                        ),
                        f("DEPLOY_RUNNER_TOKEN", "Deploy runner token", "secret"),
                        f("DEPLOY_NETWORK", "Docker network", "text"),
                        f(
                            "DEPLOY_STACK",
                            "Stack name",
                            "text",
                            "Set a different name on each stack sharing one Docker host; each then manages only its "
                            "own model containers. Leave empty on the stack whose deployments predate the setting.",
                        ),
                    ],
                ),
                SettingGroup(
                    title="Assistant",
                    description="The chat assistant of the Pipeline Canvas and Model Studio (Claude API or a local model).",
                    fields=[
                        f(
                            "ASSISTANT_PROVIDER",
                            "Provider",
                            "choice",
                            "A local server must answer the OpenAI chat API with tool calls (vLLM: "
                            "--enable-auto-tool-choice and a --tool-call-parser).",
                            [
                                SettingOption(value="anthropic", label="Claude (Anthropic API)"),
                                SettingOption(value="openai", label="Local model (OpenAI-compatible, e.g. vLLM)"),
                            ],
                        ),
                        f("ANTHROPIC_API_KEY", "Claude API key", "secret", "Empty means the assistant is off."),
                        f(
                            "ASSISTANT_BASE_URL",
                            "Local model URL",
                            "text",
                            "For a local model, e.g. http://host.docker.internal:8001/v1. Empty means the assistant is off.",
                        ),
                        f("ASSISTANT_API_KEY", "Local model key", "secret", "Only if the server was started with a key."),
                        f("ASSISTANT_MODEL", "Model", "text", "For a local model: the name the server serves."),
                        f("ASSISTANT_TIMEOUT_SECONDS", "Reply timeout (seconds)", "number"),
                    ],
                ),
            ],
        ),
    ]
