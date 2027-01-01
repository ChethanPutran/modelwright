"""Platform settings (pydantic-settings) read from backend/.env, with paths resolved under RUNTIME_PATH."""

import logging
import os
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.core.platform import runtime_settings

logger = logging.getLogger(__name__)


class Environment(StrEnum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


def home_dir(source: Path, environ: Mapping[str, str]) -> Path | None:
    """The folder that holds ``.env`` and ``var/`` when they are not the checkout's (ISS-0661); None in a checkout.

    ``MW_HOME`` names it. A worker installed as a package (the Register Machine command) has no checkout, and its code
    lies inside the virtual environment, which a reinstall replaces: it uses ``~/.modelwright``.
    """
    if named := environ.get("MW_HOME", "").strip():
        return Path(named).expanduser().resolve()
    if {"site-packages", "dist-packages"} & set(source.parts):
        return Path.home() / ".modelwright"
    return None


class Settings(BaseSettings):
    # ---------------------------------------------------------
    # Base paths
    # ---------------------------------------------------------
    # backend/ (code, defaults) and the repository root, or the home folder of an installed worker.
    ROOT: ClassVar[Path] = Path(__file__).resolve().parents[4]
    HOME_DIR: ClassVar[Path | None] = home_dir(Path(__file__).resolve(), os.environ)
    REPO_ROOT: ClassVar[Path] = HOME_DIR or ROOT.parent
    ENV_FILE: ClassVar[Path] = (HOME_DIR or ROOT) / ".env"

    # Everything a run writes (data, models, logs, MLflow runs, user settings,
    # temp files) lives under one git-ignored directory. Relative storage
    # paths below are resolved against it, so output never depends on the
    # directory the server was started from.
    RUNTIME_PATH: Path = REPO_ROOT / "var"

    # ---------------------------------------------------------
    # Application
    # ---------------------------------------------------------

    APP_NAME: str = "Modelwright"
    ENVIRONMENT: Environment = Environment.DEVELOPMENT
    DEBUG: bool = True
    SECRET_KEY: str = "your-secret-key-here-change-this-in-production"

    # ---------------------------------------------------------
    # Pipeline and Execution
    # ---------------------------------------------------------

    PIPELINE_WORKERS: int = 4
    PIPELINE_QUEUE_MAX_SIZE: int = 100
    PIPELINE_EXECUTION_TIMEOUT: int = 3600

    # Where pipeline nodes run:
    #   "local"         - in the API process (default)
    #   "shared_memory" - on Redis-backed workers started with
    #                     `python -m backend.core.pipeline.engine.orchestration.runner pipeline-worker`
    #   or the id of an execution backend an enabled plugin adds (D27 §5, core/platform/backends.py)
    ORCHESTRATION_BACKEND: str = Field(default="local", pattern=r"^[a-z][a-z0-9_-]{0,63}$")
    # Max seconds the API waits for one remote node; 0 = no limit.
    SHARED_MEMORY_NODE_TIMEOUT_SECONDS: int = 0
    # A step running on a worker that reports no progress this long is stopped: a hung step keeps its worker's
    # heartbeat alive and would block its run for ever. A paused step is not counted. 0 = no limit.
    SHARED_MEMORY_STALL_TIMEOUT_SECONDS: int = 6 * 3600
    # A worker that stops renewing its lease this long is presumed dead and
    # its node is reclaimed by another worker.
    SHARED_MEMORY_LEASE_SECONDS: int = 30

    # Compute cost report (d21 "Compute", ISS-0083): GPU-hours are priced at this rate (0 = no rate: costs are 0),
    # in this ISO 4217 currency, against this monthly budget (0 = no budget).
    COMPUTE_GPU_HOUR_RATE: float = Field(default=0.0, ge=0)
    COMPUTE_CURRENCY: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    COMPUTE_MONTHLY_BUDGET: float = Field(default=0.0, ge=0)
    # Price per GPU-hour of named machines (ISS-0185), as "machine_id=rate" entries (JSON list in .env, e.g.
    # ["lab-server-2=2.5", "workstation=0.4"]); machines not listed use COMPUTE_GPU_HOUR_RATE.
    COMPUTE_MACHINE_RATES: list[str] = Field(default_factory=list)
    # Shared workers must join with a registration token (ISS-0186): a worker without one refuses to start, and the
    # API refuses results that are not signed by a registered, unrevoked machine.
    COMPUTE_REQUIRE_REGISTRATION: bool = False
    # Per-project quotas (0 = unlimited), enforced where a step is admitted (core/pipeline/engine/quotas.py); a project
    # may override each from Compute > Quotas.
    COMPUTE_QUOTA_MAX_CONCURRENT_STEPS: int = Field(default=0, ge=0)
    COMPUTE_QUOTA_GPU_HOURS_MONTH: float = Field(default=0.0, ge=0)
    COMPUTE_QUOTA_MEMORY_GB: float = Field(default=0.0, ge=0)
    # Refuse new GPU steps once the month's cost reaches COMPUTE_MONTHLY_BUDGET (off: the budget only alerts, ISS-0185).
    COMPUTE_ENFORCE_BUDGET: bool = False
    # A higher-priority step that cannot start may stop a lower-priority running one, which is queued again and
    # continues from its latest checkpoint when it has one.
    COMPUTE_PREEMPTION: bool = False
    # Seconds a preempted step that can resume from a checkpoint gets to save one and end before it is cancelled.
    COMPUTE_PREEMPTION_GRACE_SECONDS: int = Field(default=120, ge=0, le=3600)
    # Machine pages (D28): days a step stays in the history of the machine it ran on; 0 = as long as its run is kept.
    # Older steps keep their run; only the record of where they ran is cleared (at start-up) and hidden at once.
    COMPUTE_MACHINE_HISTORY_DAYS: int = Field(default=0, ge=0, le=36_500)
    # Times a step whose worker died is put back on the queue (resuming from its latest checkpoint when it can);
    # 0 = no limit and no resume: the reclaimed step starts over, as before.
    COMPUTE_CRASH_RESUME_MAX_ATTEMPTS: int = Field(default=3, ge=0)
    # Address of the Ray cluster for ORCHESTRATION_BACKEND=ray ("auto" joins a running local cluster).
    COMPUTE_RAY_ADDRESS: str = "auto"
    # Cloud GPU machines the platform provisions (core/pipeline/compute/cloud): the SSH private key file and the user it
    # logs in as. The key is a path, never the key itself.
    COMPUTE_CLOUD_SSH_KEY_PATH: str = ""
    COMPUTE_CLOUD_SSH_USER: str = "ubuntu"
    # Cloud GPU providers (D23 phase 7b): Lambda instances are created through its API and bootstrapped over SSH with
    # COMPUTE_CLOUD_SSH_KEY_PATH (whose public key is registered at Lambda as COMPUTE_LAMBDA_SSH_KEY_NAME); RunPod pods
    # run COMPUTE_WORKER_IMAGE with the join command. Both install nothing else: the worker must reach Redis.
    COMPUTE_LAMBDA_API_KEY: str = ""
    COMPUTE_LAMBDA_API_URL: str = "https://cloud.lambda.com/api/v1"
    COMPUTE_LAMBDA_SSH_KEY_NAME: str = ""
    COMPUTE_RUNPOD_API_KEY: str = ""
    COMPUTE_RUNPOD_API_URL: str = "https://api.runpod.io/v2"
    COMPUTE_RUNPOD_CLOUD: Literal["SECURE", "COMMUNITY"] = "SECURE"
    COMPUTE_RUNPOD_DISK_GB: int = Field(default=50, ge=1, le=4096)
    # What a machine installs to run a worker instead of checking out the repository: a pip requirement for the
    # backend package, e.g. "backend[cu] @ https://host/backend-0.1.0-py3-none-any.whl" (built with `uv build --wheel`).
    COMPUTE_WORKER_PACKAGE: str = ""
    # The Redis address a machine outside the server's network joins with (ISS-0487), e.g.
    # "redis://:password@gpu-gateway.example.com:6379/0"; empty = REDIS_URL, which on Compose names a host
    # (`redis`) only the stack's own containers resolve.
    COMPUTE_WORKER_REDIS_URL: str = ""
    # The docker runtime of compute nodes (D23 §7.2): the image each unit's container runs (built from backend/Dockerfile,
    # with TORCH_EXTRA=cu for GPUs; empty = the docker runtime is not set up) and the Docker network of the containers
    # ("host" lets them reach Redis at the node's own addresses).
    COMPUTE_WORKER_IMAGE: str = ""
    COMPUTE_DOCKER_NETWORK: str = "host"
    # Engine environments of this node (D23 §10.3) as "environment=value" entries: the Python of a venv for the process
    # runtime, an image for the docker runtime. The base environment is this Python and COMPUTE_WORKER_IMAGE.
    COMPUTE_ENVIRONMENT_PYTHONS: list[str] = Field(default_factory=list)
    COMPUTE_ENVIRONMENT_IMAGES: list[str] = Field(default_factory=list)
    # The kubernetes runtime (D23 §7.3): the kubeconfig context of the cluster (empty = the in-cluster service account,
    # else the kubeconfig's current context), the namespace of the unit pods, how long a draining pod may finish its
    # step, and the image pull secret of the worker image (empty = none).
    COMPUTE_KUBERNETES_CONTEXT: str = ""
    COMPUTE_KUBERNETES_NAMESPACE: str = "modelwright"
    COMPUTE_KUBERNETES_DRAIN_SECONDS: int = Field(default=24 * 3600, ge=0)
    COMPUTE_KUBERNETES_PULL_SECRET: str = ""
    # Where the modelwright-spark plugin runs its Spark jobs (D23 §10.1): empty runs a local Spark inside the worker; a
    # cluster URL (spark://host:7077, yarn, k8s://...) sends them there. SPARK_CONF entries are 'spark.key=value'.
    SPARK_MASTER_URL: str = ""
    SPARK_CONF: list[str] = Field(default_factory=list)
    # An idle GPU compute unit may take CPU steps while no GPU step waits (D23 §8.2; core/pipeline/engine/placement.py).
    COMPUTE_IDLE_GPU_TAKES_CPU: bool = True
    # Fair share between projects (D23 §8.6): waiting steps of the project with the least use in this window go first;
    # 0 orders them by priority and age only.
    COMPUTE_FAIR_SHARE_HOURS: float = Field(default=24.0, ge=0, le=24 * 31)

    # ---------------------------------------------------------
    # Database
    # ---------------------------------------------------------

    DATABASE_URL: str = "sqlite:///./modelwright.db"

    # ---------------------------------------------------------
    # Redis
    # ---------------------------------------------------------

    REDIS_URL: str = "redis://localhost:6379"

    # ---------------------------------------------------------
    # API authentication (ISS-0001)
    # ---------------------------------------------------------

    # sha256 hashes of API tokens, comma separated ("sha256:<hex>"); empty = authentication off.
    # Create a token with `python -m backend.core.tenancy.identity.auth`.
    API_TOKENS: str = ""

    # OIDC sign-in (ISS-0001): the issuer URL turns it on. The browser signs in with authorization code + PKCE as a
    # public client; the API checks the access token's signature (issuer JWKS), issuer, expiry and audience.
    OIDC_ISSUER: str = ""
    OIDC_CLIENT_ID: str = ""
    # Expected "aud" of access tokens; empty = the client id.
    OIDC_AUDIENCE: str = ""
    OIDC_SCOPES: str = "openid profile email"
    # Claim listing the user's platform roles (viewer, developer, maintainer, admin; "modelwright:" prefix allowed).
    # Dotted paths reach nested claims, e.g. "realm_access.roles" for Keycloak.
    OIDC_ROLE_CLAIM: str = "roles"
    # Role for a signed-in user whose token names none; empty = such users are refused.
    OIDC_DEFAULT_ROLE: str = "viewer"

    # Email for team invites (core/platform/mail.py): the SMTP server turns it on; empty = the admin copies the link.
    # SMTP_SECURITY: starttls (port 587), tls (port 465) or none (a relay on a trusted network).
    SMTP_HOST: str = ""
    SMTP_PORT: int = Field(default=587, ge=1, le=65535)
    SMTP_SECURITY: Literal["starttls", "tls", "none"] = "starttls"
    SMTP_USERNAME: str = ""
    SMTP_PASSWORD: SecretStr = SecretStr("")
    # The sender, e.g. "Modelwright <ml@lab.example>"; empty = the user name.
    MAIL_FROM: str = ""

    # Run history (ISS-0004): SQLAlchemy async URL; empty = SQLite at RUNTIME_PATH/runs.db.
    # Postgres: postgresql+asyncpg://user:password@host:5432/modelwright
    RUN_STORE_URL: str = ""

    # Demo data (ISS-0190): fill an empty database with the demo project when the API starts (``backend.seed``).
    # Off by default: a new installation starts empty unless the operator asks for the demo.
    SEED_DEMO_ON_FIRST_START: bool = False

    # Audit log (d17 §13): events older than this are removed when the store starts.
    AUDIT_RETENTION_DAYS: int = Field(default=365, ge=1)

    # Project secrets (d17 §8): the key that encrypts their data keys, url-safe base64 of 32 random bytes
    # (python -c "import base64,os;print(base64.urlsafe_b64encode(os.urandom(32)).decode())"). Empty = a key file
    # under RUNTIME_PATH/keys is created (laptop mode). Changing it makes stored secrets unreadable.
    SECRETS_KEY: str = ""
    # Rotate secrets every this many days (the Secrets screen marks them due and overdue); 0 = no rotation policy.
    SECRET_ROTATION_DAYS: int = Field(default=0, ge=0)

    # ---------------------------------------------------------
    # Data collection
    # ---------------------------------------------------------

    # Scrapers refuse private, loopback, link-local (cloud metadata) and other non-public addresses (SSRF, ISS-0023).
    # Set true only to crawl an intranet you trust.
    SCRAPER_ALLOW_PRIVATE_NETWORKS: bool = False
    # Ceiling on each scraper's request rate (requests per second, polite HTTP client): a run asking for more is held to
    # it. Editable from the Settings screen (runtime_settings.py, which also holds its limits).
    SCRAPER_MAX_REQUESTS_PER_SECOND: float = 20.0
    # Data generators that call a language model (D25 phase 2) reach public HTTPS endpoints only, unless the endpoint's
    # base URL starts with one of these (a local vLLM, Ollama or llama.cpp server, e.g. "http://localhost:8001/v1").
    DATA_GENERATION_LLM_URLS: list[str] = []

    # Largest dataset upload (and the largest a zip may unpack to), in MB (ISS-0026).
    MAX_UPLOAD_MB: int = 1024

    # Stage inputs given as literal server paths must lie under RUNTIME_PATH or one of these folders (ISS-0027).
    # A JSON list in .env, e.g. ["/data/corpora"]. Set INPUT_PATH_CHECK=false only on a single-user machine you trust.
    INPUT_PATH_ROOTS: list[Path] = []
    INPUT_PATH_CHECK: bool = True

    # Plugins (d18 §6): installed Python packages that declare the `modelwright.plugins` entry point load at startup
    # (they are trusted like any dependency the operator installed). PLUGINS_ENABLED=false loads none.
    # Admins may install the plugins that ship with the platform from the Plugins screen (never any other package).
    PLUGINS_INSTALL: bool = True
    # Plugins found as folders in RUNTIME_PATH/plugins run operator-placed code in the API process, so they load only
    # when PLUGINS_ALLOW_DIRECTORY=true and an admin has enabled them.
    PLUGINS_ENABLED: bool = True
    PLUGINS_ALLOW_DIRECTORY: bool = False

    # Custom Model Studio components (d17 §4, ISS-0122): "Run Test" runs the user's PyTorch code. "off" refuses it;
    # "auto" and "on" allow it, but with authentication on only in a container (CUSTOM_CODE_ISOLATION=container).
    CUSTOM_CODE_EXECUTION: Literal["auto", "on", "off"] = "auto"
    # Isolation tier of that code. "process" (T0): a child process with limits but the server's user, files and
    # network; allowed only while authentication is off. "container" (T1): a hardened throw-away Docker container
    # (no network, read-only root, non-root, no capabilities, limits), started by the deploy runner when
    # DEPLOY_RUNNER_URL is set, else through the local Docker socket.
    CUSTOM_CODE_ISOLATION: Literal["process", "container"] = "process"
    # Image the container tier runs: a local image with Python and PyTorch, e.g. the backend image
    # (`docker build -t modelwright-backend:cpu backend`). It is never pulled automatically.
    CUSTOM_CODE_IMAGE: str = ""

    # Deploy runner (ISS-0028): when set, Docker is reached only through this separate process, so the API and the
    # workers need no Docker socket. Start it with `python -m backend.core.features.deployment.runner`; both sides share the token.
    DEPLOY_RUNNER_URL: str = ""
    DEPLOY_RUNNER_TOKEN: str = ""
    # Assistant (d21 "Assistant"): the Claude API key of the platform's chat assistant (backend/.env only; never logged).
    # Empty = the assistant answers 503 "not configured". The model and the time one reply may take.
    ANTHROPIC_API_KEY: SecretStr = SecretStr("")
    # ASSISTANT_PROVIDER "openai" talks to any OpenAI-compatible server (vLLM, llama.cpp, Ollama) at ASSISTANT_BASE_URL
    # (e.g. http://host.docker.internal:8001/v1); ASSISTANT_MODEL is then the name the server serves, and
    # ASSISTANT_API_KEY is only needed when the server was started with a key.
    ASSISTANT_PROVIDER: Literal["anthropic", "openai"] = "anthropic"
    ASSISTANT_BASE_URL: str = ""
    ASSISTANT_API_KEY: SecretStr = SecretStr("")
    ASSISTANT_MODEL: str = "claude-opus-5-5"
    ASSISTANT_TIMEOUT_SECONDS: int = Field(default=120, ge=10, le=900)
    # Deployment monitoring (d21 Monitoring): how often the API scrapes every model container's /metrics into the
    # per-minute buckets, evaluates alert rules and advances rollouts. 0 = off (no metrics, alerts or rollout steps).
    MONITORING_INTERVAL_SECONDS: int = Field(default=60, ge=0)
    # Docker network the deployer and the model containers share when the deployer itself runs in a container (Compose);
    # model servers are then health-checked by container name on it. Empty = the deployer is on the host.
    DEPLOY_NETWORK: str = ""
    # Name of this stack when several share one Docker daemon (prod and dev on a server): model containers, images and
    # rollout networks are labelled with it, and the deployer sees only its own. Empty = containers without a stack
    # label, as before the setting, so an existing stack keeps its deployments when it leaves this empty (ISS-0488).
    DEPLOY_STACK: str = ""
    # Git commit the image was built from (Dockerfile build arg BUILD_COMMIT; an image has no .git). Recorded as the
    # code version of each run (core/platform/environment.py); empty = `git rev-parse HEAD`, else the package version.
    BUILD_COMMIT: str = ""

    # Artifact store (d16 §4): "local" keeps step outputs as files under RUNTIME_PATH (workers share the folder);
    # "s3" also uploads them to S3-compatible storage (MinIO locally) so workers without the folder can fetch inputs.
    # Or the id of a storage backend an enabled plugin adds (D27 §5, core/platform/backends.py).
    ARTIFACT_STORE: str = Field(default="local", pattern=r"^[a-z][a-z0-9_-]{0,63}$")
    S3_ENDPOINT_URL: str = ""  # e.g. http://minio:9000; empty = AWS S3
    S3_BUCKET: str = "modelwright"
    S3_REGION: str = "us-east-1"
    S3_ACCESS_KEY_ID: str = ""
    S3_SECRET_ACCESS_KEY: str = ""
    # ARTIFACT_STORE=gcs: the bucket must exist; empty file = Application Default Credentials.
    GCS_BUCKET: str = "modelwright"
    GCS_SERVICE_ACCOUNT_FILE: str = ""
    # ARTIFACT_STORE=azure: a connection string, or an account URL with DefaultAzureCredential; the container is created.
    AZURE_STORAGE_CONTAINER: str = "modelwright"
    AZURE_STORAGE_CONNECTION_STRING: str = ""
    AZURE_STORAGE_ACCOUNT_URL: str = ""

    # ---------------------------------------------------------
    # Configuration paths
    # ---------------------------------------------------------

    # Shipped defaults (tracked in git).
    CONFIG_PATH: Path = ROOT / "config"

    DEFAULT_SETTINGS_FILE_PATH: Path = (
        CONFIG_PATH / "default_settings.json"
    )

    # Settings edited from the UI, and their backups (runtime, not tracked).
    USER_CONFIG_PATH: Path = Path("config")
    BACKUP_DIR: Path = Path("config/backups")

    # ---------------------------------------------------------
    # Model / Data Storage
    # ---------------------------------------------------------

    MODEL_STORAGE_PATH: Path = Path("models")
    DATA_STORAGE_PATH: Path = Path("data")
    TEMP_PATH: Path = Path("temp")
    LOG_PATH: Path = Path("logs")

    # ---------------------------------------------------------
    # API
    # ---------------------------------------------------------

    API_V1_PREFIX: str = "/api/v1"

    CORS_ORIGINS: list[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:8000",
    ]

    # ---------------------------------------------------------
    # MLflow
    # ---------------------------------------------------------

    # Where the mlflow plugin copies finished runs. A plain relative path is resolved under RUNTIME_PATH; URIs are kept.
    MLFLOW_TRACKING_URI: str = "mlruns"

    # ---------------------------------------------------------
    # Model Settings
    # ---------------------------------------------------------

    DEFAULT_MODEL: str = "bert-base-uncased"
    DEFAULT_BATCH_SIZE: int = 16
    DEFAULT_LEARNING_RATE: float = 2e-5
    DEFAULT_EPOCHS: int = 3

    # ---------------------------------------------------------
    # Deployment
    # ---------------------------------------------------------

    DEPLOYMENT_PORT: int = 8080
    DEPLOYMENT_WORKERS: int = 4

    # ---------------------------------------------------------
    # Backup
    # ---------------------------------------------------------

    BACKUP_ENABLED: bool = True
    MAX_BACKUPS: int = 10

    # ---------------------------------------------------------
    # Pydantic Settings
    # ---------------------------------------------------------

    @field_validator("COMPUTE_ENVIRONMENT_PYTHONS", "COMPUTE_ENVIRONMENT_IMAGES")
    @classmethod
    def _named_environments(cls, entries: list[str]) -> list[str]:
        for entry in entries:
            name, sep, value = entry.partition("=")
            if not sep or not name.strip() or not value.strip():
                raise ValueError(f"environment entries are 'environment=value', got {entry!r}")
        return entries

    @field_validator("SPARK_CONF")
    @classmethod
    def _spark_conf_entries(cls, entries: list[str]) -> list[str]:
        for entry in entries:
            key, sep, value = entry.partition("=")
            if not sep or not key.strip().startswith("spark.") or not value.strip():
                raise ValueError(f"SPARK_CONF entries are 'spark.key=value', got {entry!r}")
        return entries

    @field_validator("COMPUTE_MACHINE_RATES")
    @classmethod
    def _machine_rates_are_named_prices(cls, entries: list[str]) -> list[str]:
        for entry in entries:
            name, sep, rate = entry.partition("=")
            try:
                valid = bool(sep and name.strip()) and float(rate) >= 0
            except ValueError:
                valid = False
            if not valid:
                raise ValueError(f"COMPUTE_MACHINE_RATES entries are 'machine_id=rate' with rate >= 0, got {entry!r}")
        return entries

    @model_validator(mode="after")
    def _resolve_runtime_paths(self) -> "Settings":
        """Make relative runtime paths absolute under RUNTIME_PATH."""
        runtime = self.RUNTIME_PATH
        if not runtime.is_absolute():
            runtime = (self.REPO_ROOT / runtime).resolve()
        self.RUNTIME_PATH = runtime
        for name in ("USER_CONFIG_PATH", "BACKUP_DIR", "MODEL_STORAGE_PATH",
                     "DATA_STORAGE_PATH", "TEMP_PATH", "LOG_PATH"):
            path = Path(getattr(self, name))
            if not path.is_absolute():
                setattr(self, name, (runtime / path).resolve())
        uri = self.MLFLOW_TRACKING_URI
        if "://" not in uri and not Path(uri).is_absolute():
            self.MLFLOW_TRACKING_URI = str((runtime / uri).resolve())
        return self

    model_config = SettingsConfigDict(
        # Absolute, so .env is found whatever the working directory is.
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


# -------------------------------------------------------------
# Settings instance
# -------------------------------------------------------------

settings = Settings()
# Values an admin saved from the Settings screen override backend/.env (runtime_settings.py).
runtime_settings.apply_saved(settings)


# -------------------------------------------------------------
# Directory initialization
# -------------------------------------------------------------

def ensure_directories() -> None:
    """Create required application directories."""

    directories = [
        settings.MODEL_STORAGE_PATH,
        settings.DATA_STORAGE_PATH,
        settings.DATA_STORAGE_PATH / "raw",
        settings.DATA_STORAGE_PATH / "processed",
        settings.DATA_STORAGE_PATH / "uploads",
        settings.MODEL_STORAGE_PATH / "cache",
        settings.USER_CONFIG_PATH,
        settings.BACKUP_DIR,
        settings.TEMP_PATH,
        settings.LOG_PATH,
    ]

    for directory in directories:
        try:
            Path(directory).mkdir(parents=True, exist_ok=True)
        except OSError as exc:  # e.g. the deploy runner, which mounts var/ read-only
            logger.warning("Could not create %s: %s", directory, exc)


ensure_directories()


# -------------------------------------------------------------
# Debug configuration
# -------------------------------------------------------------

if settings.DEBUG:
    logger.info(
        "Configuration loaded: environment=%s debug=%s root=%s runtime=%s config=%s models=%s data=%s",
        settings.ENVIRONMENT,
        settings.DEBUG,
        settings.ROOT,
        settings.RUNTIME_PATH,
        settings.CONFIG_PATH,
        settings.MODEL_STORAGE_PATH,
        settings.DATA_STORAGE_PATH,
    )
