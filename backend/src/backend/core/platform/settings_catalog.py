"""The Settings screen's content (``GET /settings/catalog``): the platform configuration that takes effect.

Every entry is a value the code reads from ``backend/.env`` (``core/platform/config.py``), shown with the variable that
sets it; changing one means editing ``.env`` and restarting the API. The few in ``runtime_settings.py`` are ``editable``:
an admin changes them from the screen (``PATCH /settings/runtime``) within the limits given here. Secrets are reported as
set or not set, never shown, and credentials inside URLs are masked. Settings that nothing reads are not listed (ISS-0060).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.core.platform import runtime_settings
from backend.core.platform.backends import EXECUTION_BACKENDS, STORAGE_BACKENDS
from backend.core.platform.config import Settings, settings
from backend.core.platform.logging_config import mask_url_credentials
from backend.core.platform.trackers import TRACKERS

FieldType = Literal["text", "number", "boolean", "path", "list", "secret", "choice"]
# Input step of an editable setting that is not a whole number (requests per second).
STEP_FRACTION = 0.1

# Settings most installations leave at their default: tuning knobs, provider API addresses, sub-folders of the runtime
# folder, sign-in details beyond issuer and client. The screen folds them under "advanced" in their group.
ADVANCED_KEYS = frozenset(
    {
        "ENVIRONMENT",
        "DEBUG",
        "ASSISTANT_TIMEOUT_SECONDS",
        "SHARED_MEMORY_LEASE_SECONDS",
        "SHARED_MEMORY_NODE_TIMEOUT_SECONDS",
        "SHARED_MEMORY_STALL_TIMEOUT_SECONDS",
        "COMPUTE_PREEMPTION_GRACE_SECONDS",
        "COMPUTE_WORKER_REDIS_URL",
        "COMPUTE_DOCKER_NETWORK",
        "COMPUTE_ENVIRONMENT_PYTHONS",
        "COMPUTE_ENVIRONMENT_IMAGES",
        "COMPUTE_LAMBDA_API_URL",
        "COMPUTE_RUNPOD_API_URL",
        "COMPUTE_RUNPOD_DISK_GB",
        "COMPUTE_KUBERNETES_DRAIN_SECONDS",
        "COMPUTE_KUBERNETES_PULL_SECRET",
        "COMPUTE_FAIR_SHARE_HOURS",
        "DATA_STORAGE_PATH",
        "MODEL_STORAGE_PATH",
        "TEMP_PATH",
        "LOG_PATH",
        "S3_REGION",
        "OIDC_AUDIENCE",
        "OIDC_SCOPES",
        "OIDC_ROLE_CLAIM",
        "OIDC_DEFAULT_ROLE",
        "DEPLOY_STACK",
    }
)

def display_path(path: Path | str, cfg: Settings = settings) -> str:
    """A folder as the Settings screen shows it: relative to the application root (the repository, ``/app`` in Docker).

    The root itself is ``.``; a folder outside the root (a mounted volume, ``/data``) keeps its absolute path.
    """
    resolved = Path(path)
    try:
        relative = resolved.relative_to(cfg.REPO_ROOT)
    except ValueError:
        return str(resolved)
    return relative.as_posix()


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


AWS_REGIONS = [
    SettingOption(value=r, label=r)
    for r in (
        "us-east-1", "us-east-2", "us-west-1", "us-west-2", "ca-central-1", "eu-west-1", "eu-west-2", "eu-west-3",
        "eu-central-1", "eu-north-1", "ap-south-1", "ap-southeast-1", "ap-southeast-2", "ap-northeast-1",
        "ap-northeast-2", "sa-east-1",
    )
]
CURRENCIES = [SettingOption(value=c, label=c) for c in ("USD", "EUR", "GBP", "INR", "JPY", "CAD", "AUD", "CHF")]
ROLES = ("viewer", "developer", "maintainer", "admin")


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
    visible_when: dict[str, list[Any]] = Field(
        default_factory=dict,
        description="Shown only while each named setting has one of the listed values (e.g. REDIS_URL while "
        "ORCHESTRATION_BACKEND is shared_memory); empty = always shown",
    )
    pending: Any = Field(
        default=None, description="For a setting applied after a restart: the saved value waiting for that restart"
    )
    advanced: bool = Field(default=False, description="Usually left at its default; the screen folds it in its group")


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
        value = display_path(raw, cfg)
    elif isinstance(raw, str):
        value = mask_url_credentials(raw)
    elif hasattr(raw, "value"):  # enums
        value = raw.value
    else:
        value = raw
    choices = list(options or [])
    if type_ == "choice" and value not in {o.value for o in choices}:
        choices.append(SettingOption(value=value, label=f"Custom: {value}"))  # set in .env to something not listed
    field = SettingField(
        key=key, label=label, type=type_, value=value, help=help_, options=choices, advanced=key in ADVANCED_KEYS
    )
    if key in runtime_settings.EDITABLE_KEYS:
        field.editable = True
        field.min, field.max = runtime_settings.limits(key)
        field.step = 1 if isinstance(raw, int) else STEP_FRACTION
        field.requires_restart = key in runtime_settings.RESTART_REQUIRED_KEYS
        field.overridden = runtime_settings.is_overridden(cfg, key)
        field.pending = runtime_settings.pending_value(cfg, key)
    return field


def settings_catalog(cfg: Settings = settings) -> list[SettingSection]:
    """The effective configuration, grouped for the Settings screen: one section per thing an admin looks for, each in
    titled groups, with ``visible_when`` hiding fields that do not apply to the chosen mode."""

    def f(
        key: str,
        label: str,
        type_: FieldType,
        help_: str = "",
        options: list[SettingOption] | None = None,
        when: dict[str, list[Any]] | None = None,
    ) -> SettingField:
        field = _field(cfg, key, label, type_, help_, options)
        field.visible_when = when or {}
        return field

    shared = {"ORCHESTRATION_BACKEND": ["shared_memory"]}
    claude, local_model = {"ASSISTANT_PROVIDER": ["anthropic"]}, {"ASSISTANT_PROVIDER": ["openai"]}
    s3, gcs, azure = ({"ARTIFACT_STORE": [name]} for name in ("s3", "gcs", "azure"))

    return [
        SettingSection(
            id="general",
            label="General",
            icon="general",
            description="The application and its chat assistant.",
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
                SettingGroup(
                    title="Assistant",
                    description="The chat assistant of the Pipeline Canvas and Model Studio (Claude API or a local model). "
                    "It needs the Assistant plugin.",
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
                        f("ANTHROPIC_API_KEY", "Claude API key", "secret", "Empty means the assistant is off.", when=claude),
                        f(
                            "ASSISTANT_BASE_URL",
                            "Local model URL",
                            "text",
                            "For a local model, e.g. http://host.docker.internal:8001/v1. Empty means the assistant is off.",
                            when=local_model,
                        ),
                        f(
                            "ASSISTANT_API_KEY",
                            "Local model key",
                            "secret",
                            "Only if the server was started with a key.",
                            when=local_model,
                        ),
                        f("ASSISTANT_MODEL", "Model", "text", "For a local model: the name the server serves.", when=local_model),
                        f("ASSISTANT_TIMEOUT_SECONDS", "Reply timeout (seconds)", "number"),
                    ],
                ),
            ],
        ),
        SettingSection(
            id="execution",
            label="Execution",
            icon="execution",
            description="Where pipeline steps run and what happens when one cannot start or its worker dies.",
            groups=[
                SettingGroup(
                    title="Where steps run",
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
                                *(  # from plugins (D27 §5)
                                    SettingOption(value=b.id, label=b.label) for b in EXECUTION_BACKENDS.values()
                                ),
                            ],
                        ),
                        f(
                            "PIPELINE_WORKERS",
                            "Parallel steps",
                            "number",
                            "Steps this API runs at once, over all runs; further steps wait. A change applies at once. "
                            "Steps on workers are limited by the workers.",
                        ),
                        f("REDIS_URL", "Redis", "text", "The queue shared workers take steps from.", when=shared),
                        f("SHARED_MEMORY_LEASE_SECONDS", "Worker lease (s)", "number", when=shared),
                        f("SHARED_MEMORY_NODE_TIMEOUT_SECONDS", "Step timeout (s)", "number", "0 means no limit.", when=shared),
                        f("SHARED_MEMORY_STALL_TIMEOUT_SECONDS", "Stall timeout (s)", "number",
                          "A step that reports no progress this long is stopped. 0 means no limit.", when=shared),
                        f(
                            "COMPUTE_IDLE_GPU_TAKES_CPU",
                            "Idle GPU units take CPU steps",
                            "boolean",
                            "A GPU unit with nothing to do may run a CPU step while no GPU step waits.",
                            when=shared,
                        ),
                        *(  # the distributed plugin's backend
                            [
                                f(
                                    "COMPUTE_RAY_ADDRESS",
                                    "Ray address",
                                    "text",
                                    "The Ray cluster steps run on.",
                                    when={"ORCHESTRATION_BACKEND": ["ray"]},
                                )
                            ]
                            if "ray" in EXECUTION_BACKENDS
                            else []
                        ),
                    ],
                ),
                SettingGroup(
                    title="Recovery and priority",
                    description="What happens when a step cannot start or its worker dies.",
                    fields=[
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
                            when={"COMPUTE_PREEMPTION": [True]},
                        ),
                        f(
                            "COMPUTE_CRASH_RESUME_MAX_ATTEMPTS",
                            "Crash resume attempts",
                            "number",
                            "Times a step whose worker died is queued again, resuming from its latest checkpoint. "
                            "0 means no limit and no resume.",
                        ),
                    ],
                ),
            ],
        ),
        SettingSection(
            id="machines",
            label="Machines",
            icon="machines",
            description="Machines that join as workers, the containers they run, cloud GPUs and clusters.",
            groups=[
                SettingGroup(
                    title="Joining machines",
                    description="What Register Machine (Compute) gives a new machine.",
                    fields=[
                        f(
                            "COMPUTE_REQUIRE_REGISTRATION",
                            "Require machine registration",
                            "boolean",
                            "Shared workers must join with a token; results of unregistered machines are refused.",
                        ),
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
                    ],
                ),
                SettingGroup(
                    title="Worker containers and environments",
                    fields=[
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
                    ],
                ),
                SettingGroup(
                    title="Cloud GPUs",
                    description="Machines the Compute screen creates or reaches: over SSH, on Lambda Cloud or on RunPod.",
                    fields=[
                        f(
                            "COMPUTE_CLOUD_SSH_KEY_PATH",
                            "Cloud GPU SSH key file",
                            "path",
                            "Private key used to start workers on provisioned GPU machines.",
                        ),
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
                        f(
                            "COMPUTE_RUNPOD_CLOUD",
                            "RunPod cloud",
                            "choice",
                            options=[
                                SettingOption(value="SECURE", label="Secure cloud"),
                                SettingOption(value="COMMUNITY", label="Community cloud"),
                            ],
                        ),
                        f("COMPUTE_RUNPOD_DISK_GB", "RunPod container disk (GB)", "number"),
                    ],
                ),
                SettingGroup(
                    title="Machine history",
                    description="The finished steps each machine's page lists.",
                    fields=[
                        f(
                            "COMPUTE_MACHINE_HISTORY_DAYS",
                            "Keep machine history (days)",
                            "number",
                            "0 keeps it as long as the runs. Older steps keep their run; only where they ran is "
                            "forgotten.",
                        ),
                    ],
                ),
                SettingGroup(
                    title="Kubernetes",
                    description="The cluster a kubernetes node runs its worker pods in.",
                    fields=[
                        f(
                            "COMPUTE_KUBERNETES_CONTEXT",
                            "Kubernetes context",
                            "text",
                            "kubeconfig context of the cluster; empty = the in-cluster service account, else the "
                            "current context.",
                        ),
                        f("COMPUTE_KUBERNETES_NAMESPACE", "Kubernetes namespace", "text", "Namespace of the worker pods."),
                        f(
                            "COMPUTE_KUBERNETES_DRAIN_SECONDS",
                            "Kubernetes drain time (s)",
                            "number",
                            "How long a stopping worker pod may finish its step before it is killed.",
                        ),
                        f("COMPUTE_KUBERNETES_PULL_SECRET", "Kubernetes image pull secret", "text"),
                    ],
                ),
                SettingGroup(
                    title="Spark",
                    description="Where the Spark plugin (modelwright-spark) runs its jobs.",
                    fields=[
                        f(
                            "SPARK_MASTER_URL",
                            "Spark cluster",
                            "text",
                            "spark://host:7077, yarn or k8s://...; empty = a local Spark inside the worker.",
                        ),
                        f("SPARK_CONF", "Spark settings", "list", "spark.key=value entries passed to every Spark job."),
                    ],
                ),
            ],
        ),
        SettingSection(
            id="costs",
            label="Costs & quotas",
            icon="costs",
            description="How compute is priced, the monthly budget and the limits each project gets.",
            groups=[
                SettingGroup(
                    title="Prices",
                    description="The Compute screen prices GPU-hours of steps with these values.",
                    fields=[
                        f("COMPUTE_GPU_HOUR_RATE", "Price per GPU-hour", "number", "0 means no rate (costs show 0)."),
                        f("COMPUTE_CURRENCY", "Currency", "choice", options=CURRENCIES),
                        f(
                            "COMPUTE_MACHINE_RATES",
                            "Machine rates",
                            "list",
                            "machine_id=price per GPU-hour; other machines use the price above.",
                        ),
                    ],
                ),
                SettingGroup(
                    title="Budget",
                    fields=[
                        f("COMPUTE_MONTHLY_BUDGET", "Monthly budget", "number", "0 means no budget."),
                        f(
                            "COMPUTE_ENFORCE_BUDGET",
                            "Enforce the monthly budget",
                            "boolean",
                            "Refuse new GPU steps once the month's cost reaches the budget.",
                        ),
                    ],
                ),
                SettingGroup(
                    title="Per-project quotas",
                    description="Limits per project; a project can override them from Compute.",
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
                    ],
                ),
            ],
        ),
        SettingSection(
            id="storage",
            label="Storage",
            icon="storage",
            description="Where runs write, the run history and the artifact store.",
            groups=[
                SettingGroup(
                    title="Folders",
                    description="Where runs read and write, shown relative to the application root (/app in Docker). Relative values in .env are resolved under the runtime folder.",
                    fields=[
                        f("RUNTIME_PATH", "Runtime folder", "path"),
                        f("DATA_STORAGE_PATH", "Data", "path"),
                        f("MODEL_STORAGE_PATH", "Models", "path"),
                        f("TEMP_PATH", "Temporary files", "path"),
                        f("LOG_PATH", "Logs", "path"),
                    ],
                ),
                SettingGroup(
                    title="Run history",
                    fields=[
                        f("RUN_STORE_URL", "Run history database", "text", "Empty means SQLite at var/runs.db."),
                        *(  # the mlflow plugin's tracker
                            [
                                f(
                                    "MLFLOW_TRACKING_URI",
                                    "MLflow",
                                    "text",
                                    "The MLflow server or folder that finished runs are copied to.",
                                )
                            ]
                            if "mlflow" in TRACKERS
                            else []
                        ),
                    ],
                ),
                SettingGroup(
                    title="Artifact store",
                    fields=[
                        f(
                            "ARTIFACT_STORE",
                            "Artifact store",
                            "choice",
                            "Where step outputs are kept. Anything but this machine also uploads them, so workers on "
                            "other machines can fetch their inputs.",
                            options=[
                                SettingOption(value="local", label="This machine's folder only"),
                                SettingOption(value="s3", label="Amazon S3 or S3-compatible (MinIO)"),
                                SettingOption(value="gcs", label="Google Cloud Storage"),
                                SettingOption(value="azure", label="Azure Blob Storage"),
                                *(SettingOption(value=b.id, label=b.label) for b in STORAGE_BACKENDS.values()),
                            ],
                        ),
                        f("S3_ENDPOINT_URL", "S3 endpoint", "text", "Empty means AWS S3.", when=s3),
                        f("S3_BUCKET", "S3 bucket", "text", when=s3),
                        f("S3_REGION", "S3 region", "choice", options=AWS_REGIONS, when=s3),
                        f("S3_ACCESS_KEY_ID", "S3 access key", "secret", when=s3),
                        f("S3_SECRET_ACCESS_KEY", "S3 secret key", "secret", when=s3),
                        f("GCS_BUCKET", "GCS bucket", "text", "The bucket must already exist.", when=gcs),
                        f(
                            "GCS_SERVICE_ACCOUNT_FILE",
                            "GCS service account file",
                            "path",
                            "Empty means Application Default Credentials (gcloud auth application-default login, "
                            "or the machine's service account).",
                            when=gcs,
                        ),
                        f("AZURE_STORAGE_CONTAINER", "Azure container", "text", "Created if missing.", when=azure),
                        f(
                            "AZURE_STORAGE_CONNECTION_STRING",
                            "Azure connection string",
                            "secret",
                            "Or set the account URL below and sign in with DefaultAzureCredential.",
                            when=azure,
                        ),
                        f("AZURE_STORAGE_ACCOUNT_URL", "Azure account URL", "text", when=azure),
                    ],
                ),
            ],
        ),
        SettingSection(
            id="data",
            label="Data inputs",
            icon="data",
            description="What stages, uploads, scrapers and data generators may read or reach.",
            groups=[
                SettingGroup(
                    title="Uploads",
                    fields=[f("MAX_UPLOAD_MB", "Upload limit (MB)", "number", "Checked from the next upload.")],
                ),
                SettingGroup(
                    title="Input paths",
                    fields=[
                        f(
                            "INPUT_PATH_ROOTS",
                            "Extra input folders",
                            "list",
                            "Folders stage inputs may read besides the runtime folder.",
                        ),
                        f("INPUT_PATH_CHECK", "Check input paths", "boolean"),
                    ],
                ),
                SettingGroup(
                    title="Scrapers and model servers",
                    fields=[
                        f(
                            "SCRAPER_MAX_REQUESTS_PER_SECOND",
                            "Scraper rate ceiling (requests/s)",
                            "number",
                            "Each scraper is held to it, whatever its run asks for; applies from the next run "
                            "(shared workers: after they restart).",
                        ),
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
            label="Security",
            icon="security",
            description="Sign-in, secrets, the audit log and which browsers may call the API.",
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
                        f(
                            "OIDC_DEFAULT_ROLE",
                            "Default role",
                            "choice",
                            "The role of a signed-in user whose token carries none.",
                            options=[SettingOption(value=r, label=r.capitalize()) for r in ROLES],
                        ),
                    ],
                ),
                SettingGroup(
                    title="Email",
                    description="Sends team invites. With no mail server, the admin copies the invite link.",
                    fields=[
                        f("SMTP_HOST", "Mail server (SMTP)", "text"),
                        f("SMTP_PORT", "Port", "number"),
                        f(
                            "SMTP_SECURITY",
                            "Encryption",
                            "choice",
                            options=[
                                SettingOption(value="starttls", label="STARTTLS (port 587)"),
                                SettingOption(value="tls", label="TLS (port 465)"),
                                SettingOption(value="none", label="None"),
                            ],
                        ),
                        f("SMTP_USERNAME", "User name", "text"),
                        f("SMTP_PASSWORD", "Password", "secret"),
                        f("MAIL_FROM", "Sender", "text", "Empty means the user name."),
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
            label="Deployment",
            icon="deployment",
            description="How model servers are built and started.",
            groups=[
                SettingGroup(
                    title="Model containers",
                    fields=[
                        f(
                            "DEPLOY_RUNNER_URL",
                            "Deploy runner",
                            "choice",
                            "Where Docker work for deployments runs. A runner on another address shows as custom.",
                            options=[
                                SettingOption(value="", label="This machine's Docker socket"),
                                SettingOption(value="http://deploy-runner:8100", label="The Compose deploy-runner service"),
                            ],
                        ),
                        f("DEPLOY_RUNNER_TOKEN", "Deploy runner token", "secret"),
                        f(
                            "DEPLOY_NETWORK",
                            "Docker network",
                            "choice",
                            options=[
                                SettingOption(value="", label="The host network"),
                                SettingOption(value="modelwright-models", label="The Compose model network"),
                            ],
                        ),
                        f(
                            "DEPLOY_STACK",
                            "Stack name",
                            "text",
                            "Set a different name on each stack sharing one Docker host; each then manages only its "
                            "own model containers. Leave empty on the stack whose deployments predate the setting.",
                        ),
                    ],
                ),
            ],
        ),
    ]
