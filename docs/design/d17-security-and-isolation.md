# D17: Security and isolation for user code

Purpose: define the threat model, isolation tiers, identity and access control, secrets handling and supply-chain rules for a platform whose core feature is running other people's code.

Status: draft. First slice implemented 2026-12-18 (`feat/platform-foundations`):
- **API tokens (`core/tenancy/identity/auth.py`):** `API_TOKENS` holds sha256 hashes. HTTP sends `Authorization: Bearer`; WebSockets send the token as a second subprotocol after `modelwright.bearer` (`llm-platform.bearer` from before the rename is still accepted), which keeps it out of access logs. `/health` and CORS preflight stay open, and a malformed setting fails closed. With the setting empty, authentication is off and a startup warning says so.
- **Scraper SSRF guard (`core/engines/data_collection/sources.py`):** a resolver drops non-public addresses, and trace hooks check IP-literal hosts on the first request and on every redirect target.
- **Removed endpoint:** `POST /settings/env` is gone.
Second slice 2026-12-18 (`feat/auth-roles`, §9):
- **Users and roles (`core/tenancy/identity/store.py`):** platform-wide roles viewer < developer < maintainer < admin; users and tokens are stored in the run-history database (migration 0003). The token in `API_TOKENS` is the bootstrap admin (`local:admin`).
- **Personal API tokens:** `lft_` tokens created at `/auth/tokens` and on the Team and access page (`/team`; `/access` until 2026-12-29). They are shown once and stored as sha256; they can expire and be revoked; a token's role is at most its owner's. When a token is used, the effective role is the lower of the token's and the owner's, so demoting or disabling a user also limits their tokens.
- **OIDC (`core/tenancy/identity/oidc.py`, `frontend/src/services/oidc.js`):** the SPA signs in with authorization code + PKCE as a public client and sends the access token. The API checks the RS/PS/ES signature against the issuer's JWKS (refetched on an unknown key id, at most once a minute), plus issuer, audience (`OIDC_AUDIENCE` or the client id) and expiry. The role comes from `OIDC_ROLE_CLAIM` (dotted path, `modelwright:` or the older `llm-platform:` prefix allowed), with `OIDC_DEFAULT_ROLE` as the fallback. Signed-in users are recorded and can be disabled; verified tokens are cached for at most 60 s.
- **Authorisation (`auth.action_for`, `auth.require`):** GET and side-effect-free POSTs (validate, codegen, encode/decode) need viewer; other writes need developer; `/deployment` writes, and pipelines with a deployment step, need maintainer; every `/settings` request (reads too, except `POST /settings/validate`; ISS-0699) and other users' tokens need admin. WebSockets need viewer.

Third slice 2026-12-18 (`feat/projects`, §9.2): projects with members and per-project roles (`core/tenancy/identity/store.py`, migration 0004). The UI sends the chosen project as `X-Project-Id`, and the middleware checks the caller's role in that project. That role is the platform role in the shared `default` project and the membership role elsewhere; platform admins are admins everywhere, and a token restricted below its owner's role keeps that limit. Runs, model graphs and datasets record their project; list and by-id routes only show the current project's (others answer 404), and a pipeline may not name another project's graph. Remaining gaps are ISS-0046.

Fourth slice 2026-12-18 (`fix/project-scoping-gaps`, ISS-0046/0047): WebSockets carry the project (`?project=`) and are authenticated on every route; subscriptions and live broadcasts stay within the project; jobs record their project and per-stage job routes are scoped; stage inputs given as paths may not point into another project's datasets or run outputs; empty projects can be deleted.

Fifth slice 2026-12-18 (`feat/project-workspaces`, ISS-0057): projects are workspaces, like chats. A browser that has not opened a project starts on the Projects page (`/projects`: create, open, rename, delete when empty); the sidebar lists the projects with a New project button, and opening one reloads the app in it. What the UI keeps in the browser is stored per project. Stage statistics and the model-container list and delete are limited to the current project (a container whose deployment job is unknown counts as `default`). With authentication off the caller is an anonymous admin, so the isolation is organisational, not a security boundary.

Not yet: audit log, CLI device flow, refresh tokens in the UI (a user signs in again when the access token expires), sandboxing.

Related: [01-audit.md](01-audit.md), [d06-high-level-architecture.md](d06-high-level-architecture.md), [d11-data-pipeline-architecture.md](d11-data-pipeline-architecture.md), [d13-training-execution.md](d13-training-execution.md), [d14-distributed-orchestration.md](d14-distributed-orchestration.md), [d15-scheduling-and-recovery.md](d15-scheduling-and-recovery.md), [d16-storage-and-experiments.md](d16-storage-and-experiments.md), [d18-api-and-plugins.md](d18-api-and-plugins.md), [d19-mvp-and-roadmap.md](d19-mvp-and-roadmap.md).

## 1. Why this matters more than usual

The spec requires arbitrary Python/PyTorch (custom components, custom forward functions, custom training loops, custom transforms, plugins, imported models). In a single-user laptop deployment that is acceptable: the user attacks only themselves. The moment two users, or one user and a shared GPU server, or an imported model from the internet are involved, **every one of those features is remote code execution by design**. The security model therefore cannot be "prevent code execution"; it must be "contain code execution": decide where it runs, with what identity, what it can reach and what it can leave behind.

## 2. Current state (verified in code)

The current system was built as a single-user local tool. These findings are the baseline the roadmap has to fix (Phase 0 in [d19](d19-mvp-and-roadmap.md)):

| # | Finding | Evidence | Severity once multi-user |
|---|---|---|---|
| F1 | **No authentication or authorisation** on any REST route or the WebSocket. Clients pick their own `client_id`. | `main.py` mounts all routers with no dependency; `api/routes/general.py` `@router.websocket("/ws/{client_id}")` | Critical |
| F2 | Unauthenticated `POST /api/v1/settings/env` sets process environment variables with prefixes `APP_`, `ML_`, `MODEL_`, `DATA_`, `API_`, `DB_`, `REDIS_` at runtime, and persists some (e.g. `DATA_STORAGE_PATH`) to settings. | `controllers/settings_controller.py` `update_environment_variable` | High |
| F3 | Default `SECRET_KEY = "your-secret-key-here-change-this-in-production"`. | `core/platform/config.py` | High once tokens are signed with it |
| F4 | `backend/.env` holds real secrets. It is git-ignored (good), but `backend/` has **no `.dockerignore`** and `backend/Dockerfile` does `COPY . .`, and `docker-compose.shared-memory.yml` builds with `context: .`, so the `.env` file is copied into every built image. Keys should be rotated (the audit already says so). | `backend/Dockerfile`, compose file | High |
| F5 | Pickle-based model files. The optimizer saves int8-quantized models with `torch.save(qmodel, ".../model.pt")` (whole-module pickle); evaluation and the generated model server load them with `torch.load(..., weights_only=False)`. Legacy `core/optimization/base.py`, `core/features/deployment/onnx.py` and `core/features/deployment/torchserve.py` also use bare `torch.load`/`torch.save`. | `core/engines/ml/optimization/optimize.py`, `core/engines/ml/modalities/text/evaluate.py`, `core/engines/ml/serving/deploy.py` (`SERVER_PY`) | High (RCE on load if an attacker can place a model file). **Fixed for the live pipeline (ISS-0003):** int8 models are state dicts loaded with `weights_only=True`; legacy modules untouched |
| F6 | Stage inputs accept **literal server paths** (`artifact_resolver.py`: "anything else: a literal path / model name, kept as is"), so a pipeline can read any file the worker can read. | `core/pipeline/engine/artifact_resolver.py` | High. **Fixed (ISS-0027):** literal paths must resolve under `RUNTIME_PATH` or `INPUT_PATH_ROOTS` |
| F7 | The API process talks to the Docker daemon (`docker.from_env()`) to build and run model servers. Docker socket access is root-equivalent on the host. | `core/engines/ml/serving/deploy.py` | High |
| F8 | Deployed model containers publish their port on all interfaces with no auth, run as root (`python:3.12-slim` default user), with memory and CPU limits but no read-only rootfs, capability drop or pids limit. | `core/engines/ml/serving/deploy.py` `containers.run(...)` | Medium. **Partly fixed (ISS-0024):** loopback bind by default, non-root user, optional per-deployment API key; no read-only rootfs or capability drop yet |
| F9 | Redis (the orchestration control plane) is published on host port 6379 without password or TLS. Task payloads are JSON (good: no pickle), but anyone who can reach Redis can enqueue or alter tasks. | `docker-compose.shared-memory.yml`, `engine/orchestration/pipeline_bridge.py` | High on any shared network |
| F10 | Upload reads the whole file into memory with no size limit. | `api/routes/preprocessing.py` `/upload` | Medium (DoS) |
| F11 | Web scraper SSRF: `_allowed_url` filters by domain blocklist and extension only; it does not reject private, loopback or link-local addresses (e.g. cloud metadata at 169.254.169.254). Links come from scraped pages, i.e. third-party content. | `core/engines/data_collection/sources.py` | Medium; High on cloud VMs |
| F12 | Base image not pinned by digest, runs as root, ships a JDK and Spark that the current pipeline does not use, and its `CMD` points at a non-existent `app.main:app` (compose overrides it). | `backend/Dockerfile` | Medium (attack surface, hygiene) |

Things done right already, worth keeping: the `web` scraper honours robots.txt via `urllib.robotparser` with an honest User-Agent and per-scraper rate limits and concurrency caps (`PoliteHttpClient`); Redis task transport is JSON, not pickle; trainer and most optimizer paths save with `safe_serialization=True` (safetensors); no `trust_remote_code=True` anywhere in `core/engines/ml`. The legacy `core/engines/data_collection/web_scraper.py`, which sent a browser User-Agent without a robots.txt check, has been deleted (ISS-0055).

## 3. Threat model

### 3.1 Assets

User datasets (possibly PII or proprietary), model weights, cloud credentials (S3, HF, Kaggle, cloud compute), platform credentials (database, object store, signing keys), GPU capacity (crypto-mining target), deployed endpoints (availability, outputs), other tenants' everything, and the host infrastructure.

### 3.2 Actors

| Actor | Capability |
|---|---|
| Authenticated user, honest | Writes buggy code that exhausts memory, fills disks, leaks secrets into logs |
| Authenticated user, malicious (or with a stolen token) | Writes arbitrary Python in custom nodes, training loops, transforms; uploads crafted files |
| Plugin author (third party) | Ships code that runs in workers and possibly in the control plane |
| Model/dataset publisher on the internet | Provides pickle files, HF repos with remote code, poisoned data |
| Scraped website | Serves hostile HTML, redirects to internal addresses, decompression bombs |
| Endpoint caller | Sends inputs to deployed models (DoS, prompt injection for LLMs, extraction) |
| Network attacker | Reaches exposed Redis, Docker, Postgres, MinIO, unauthenticated APIs |

### 3.3 Attack surfaces and controls

```mermaid
flowchart LR
  U[Browser / SDK] -->|OIDC tokens, TLS| API[Control plane API]
  API -->|job spec only, no code exec| Q[(Redis queues)]
  API --> PG[(Postgres)]
  Q --> RUN[Runner agent]
  RUN -->|creates| SB[Sandboxed job container: user code]
  SB -->|scoped, short-lived creds| OS[(Object store)]
  SB -->|egress proxy, allowlist| NET[Internet]
  SB -.->|blocked| META[Cloud metadata / internal services]
  API -->|deploy request| DEP[Deployer service]
  DEP --> EP[Model endpoint container]
  EP -->|API keys, rate limit| CALLER[Endpoint callers]
```

| Surface | Main threats | Controls |
|---|---|---|
| Custom nodes, training loops, transforms, plugins | RCE, container escape, credential theft, lateral movement, mining | Isolation tiers (section 4), no secrets in env by default, egress policy, quotas |
| Model import (`.pt`, `.bin`, `.pkl`, `.ckpt`, HF repos) | Pickle RCE at load time; `trust_remote_code` | Safe formats (section 7); load untrusted files only inside sandboxes |
| Data import and scraping | SSRF, zip bombs, malformed media exploiting decoders (image/video libraries have a long CVE history), poisoned data | Fetch in sandbox, private-IP blocking, size/ratio limits, decode in sandbox |
| Control plane API | Auth bypass, IDOR across projects, path injection (F6), env mutation (F2) | OIDC + RBAC, object-store URIs instead of paths, remove `/settings/env` |
| Orchestration plane | Queue injection (F9), Docker socket (F7) | Private network, auth, TLS; runner agent owns container creation, not the API |
| Deployed endpoints | Unauthenticated access, DoS, model theft | Gateway with API keys, rate limits, private by default |
| Frontend | XSS from rendered dataset content (HTML, SVG, markdown in samples) | Render untrusted content as text or sandboxed iframes; strict CSP |
| Supply chain | Malicious PyPI packages, typosquats in user requirements | Pinned base images, mirrors, scanning (section 9) |

## 4. Isolation tiers for user code

Hard rule from the shared baseline: **user code never runs in the API process**. The API validates and stores specs; a runner agent on each compute node launches jobs in an isolation tier chosen by policy.

### 4.1 Options

| Tier | Mechanism | Isolation strength | GPU support | Overhead | Operational cost |
|---|---|---|---|---|---|
| T0: process | Subprocess in the worker, same user | None between tenants | Native | None | None |
| T1: hardened container | Docker/containerd with: non-root UID, `--cap-drop=ALL`, `no-new-privileges`, default or custom seccomp, AppArmor/SELinux, read-only rootfs + tmpfs scratch, cgroup limits (CPU, memory, pids, ephemeral storage), no host network, no Docker socket, no host mounts except a per-job scratch volume, user namespaces where available | Shares host kernel; kernel bugs and GPU driver bugs are escape paths | Native via NVIDIA Container Toolkit (CDI) | Negligible | Low |
| T2: gVisor (`runsc`) | User-space kernel intercepts syscalls | Strong syscall-level isolation | Supported via `nvproxy` for a subset of NVIDIA drivers and CUDA features (check supported driver versions and frameworks; as of 2025 it covered common PyTorch workloads but not every feature) | Syscall-heavy and I/O-heavy workloads slower (data loading); GPU compute itself near native | Medium |
| T3: microVM (Kata Containers with Cloud Hypervisor/QEMU; Firecracker) | Hardware virtualisation, separate guest kernel | Strongest practical isolation | Kata: GPU passthrough via VFIO (whole GPU, or MIG/vGPU with extra setup); Firecracker: no PCI/GPU passthrough as of 2025, so CPU-only | Boot seconds, memory overhead per VM, passthrough requires IOMMU and gives the VM the whole device | High |
| T4: dedicated node | One tenant per machine (or per cloud VM) | Physical | Full | Utilisation loss | Medium (cloud: just separate VMs) |

GPU-specific concerns, regardless of tier:

- GPU memory may not be scrubbed between jobs on all drivers/configurations; a subsequent tenant could read residue. Mitigations: whole-GPU allocation per tenant, MIG partitions (on supporting GPUs) for hard partitioning, or zeroing allocations at job start in the platform runtime (partial).
- The GPU driver is a large kernel attack surface shared under T1 and T2. Only T3 with passthrough or T4 avoids sharing it with other tenants.
- Multi-node NCCL traffic needs high-bandwidth interconnects (InfiniBand/RoCE); these are hard to place behind network policy and are usually isolated by dedicating the fabric partition or nodes to a tenant.

### 4.2 Recommendation

Choose the tier by **deployment mode** and **trust**, not one tier for everything:

| Deployment mode | Default tier | Rationale |
|---|---|---|
| Single user, laptop/workstation (today's use) | T1 (hardened container), T0 allowed for debugging with an explicit flag | Protects the host from imported pickles and buggy code; cheap |
| Team, self-hosted, mutually trusting users | T1 + per-project network policy | Trust is organisational; isolation prevents accidents and limits blast radius |
| Multi-tenant SaaS / untrusted users, CPU jobs and previews | T2 (gVisor) or T3 (Firecracker) | Previews and data transforms are short and CPU-bound; microVMs fit well |
| Multi-tenant, GPU jobs | T4 (dedicated nodes or cloud VMs per tenant) or T3 with VFIO passthrough of whole GPUs | Shared-kernel GPU isolation is not trustworthy enough for hostile tenants |
| Plugins in the control plane | Not allowed; only declarative manifests are read there | See d18 |

Implement T1 first (Phase 0/1). It is **Straightforward** with Docker or Kubernetes pod security settings (`runAsNonRoot`, `readOnlyRootFilesystem`, `allowPrivilegeEscalation: false`, `capabilities.drop: [ALL]`, `seccompProfile: RuntimeDefault`, Pod Security Admission "restricted"). gVisor and Kata are selected per job through Kubernetes `RuntimeClass`, so adding T2/T3 later does not change job specs: **Substantial engineering**, mostly operational (node pools, driver compatibility testing). Running hostile multi-tenant GPU jobs safely on shared nodes remains partly **Research**/vendor-dependent.

### 4.3 Resource limits

Every job gets: CPU and memory limits, pids limit, ephemeral storage limit, wall-clock timeout, GPU count, and a maximum number of concurrent jobs per project. Preview executions (data graph previews, shape-probe runs in Model Studio) get small fixed budgets (e.g. 2 CPU, 4 GB, 60 s) so interactive features cannot be used for mining. Abuse detection: alert on sustained 100% GPU utilisation in jobs with no metrics reported, and on egress volume anomalies.

### 4.4 What runs today: custom component tests (T0 or T1, 2026-12-19)

The first user code the platform runs is the "Run Test" of a custom Model Studio component
(`POST /model-studio/custom-components/{id}/test`, `core/engines/model_studio/custom_components.py`). The API never runs
it: it only parses the source (`ast`) and evaluates the declarative shape rule with the safe expression evaluator. One
forward pass of `core/engines/model_studio/custom_runner.py` (which imports nothing from the platform) runs at the tier
`CUSTOM_CODE_ISOLATION` names:

- **T0, `process` (default).** A child process `python -I custom_runner.py` with no inherited environment (`PATH`, a
  scratch `HOME`/`TMPDIR`, `OMP_NUM_THREADS=1`; no `backend/.env` values, tokens or store credentials) in a temporary
  folder removed afterwards. The child lowers its own limits before it reads the user's code: CPU seconds, address
  space and no core dumps (`ModelStudioConfig.custom_test_*`), plus a wall-clock timeout from the API. Not contained:
  it runs as the server's user, can read what that user can read and can open network connections.
- **T1, `container`** (`core/engines/model_studio/custom_sandbox.py`). A throw-away container of `CUSTOM_CODE_IMAGE` (a
  local image with Python and PyTorch, e.g. the backend image; never pulled automatically) with `network_mode=none`, a
  read-only root filesystem, user 65534, `cap_drop=ALL`, `no-new-privileges`, `ipc_mode=none`, Docker's default
  seccomp profile, pids, memory (swap equal to memory, so none) and CPU limits (`ModelStudioConfig.custom_container_*`,
  `custom_test_memory_mb`), no core dumps and a `noexec,nosuid,nodev` tmpfs at `/tmp` as the only writable place. Nothing
  of the host is mounted: the runner arrives as the `python -I -c` argument and the request (component source and test
  shapes) in one environment variable. A bind mount would name a path on the Docker host, which a deploy runner inside
  Compose does not share. The runner's own limits still apply inside. After the test limit plus a start allowance
  (`custom_container_start_seconds`) the container is killed; it is always removed (label `modelwright.custom-test`).
  With `DEPLOY_RUNNER_URL` set the deploy runner (§11, ISS-0028) starts it (`POST /custom-tests`, token-protected, its own
  `CUSTOM_CODE_IMAGE`), so the API holds no Docker socket; otherwise the API process uses the local socket. No Docker,
  no image or an unreachable runner is a 503 that says what to fix.
- **Tier rule** (`custom_components.check_execution`): `CUSTOM_CODE_EXECUTION=off` refuses with 403. With
  authentication on, only the container tier runs user code (`auto` and `on` alike); without it both tiers run (the
  single trusted local user of §4.2). With auth on the route also needs the write role.
- Test inputs are capped in elements; the reply is the runner's last stdout line, and what the user's code prints goes
  to stderr.
- **Not yet:** T1 is not the default for the single-user case as §4.2 recommends (it needs an image with torch on the
  host), no user-namespace remapping or custom AppArmor profile is set, and there is no GPU in the test container.
  Registered custom components are not yet usable in graphs (ISS-0123), so generated code, the dry-run, training and
  serving still run only core-library code.

### 4.5 Data-pipeline previews (separate process, 2026-12-19)

A data-pipeline preview decodes user-supplied files (images, tables) with platform code only. It runs in a child
process (`core/features/data_pipelines/preview_worker.py`, `spawn`), so a decoder stuck on a crafted file cannot hold
an API thread: the API kills the child once the preview's time limit plus a grace has passed (ISS-0159). The child gets
only the dataset store root and the path-check settings it needs; it runs as the server's user without resource limits,
like T0 (ISS-0122 covers T1).

## 5. Network egress policy

Default-deny egress for job containers, with these allowances:

1. The object store endpoint (with scoped credentials, section 6).
2. The platform's event/metrics ingestion endpoint (authenticated with a per-run token).
3. Package mirrors (PyPI/conda proxies run by the platform) for jobs that install dependencies; preferably dependencies are baked into images at build time instead.
4. Model and dataset hubs through an egress proxy (Envoy/Squid) that logs destinations and can apply allowlists per project (e.g. `huggingface.co`, `*.kaggle.com`).
5. Scrape connector jobs: open internet through the proxy, but **private, loopback, link-local and metadata ranges are blocked at the proxy and re-checked after DNS resolution and on every redirect** (fixes F11).

Peer-to-peer traffic between workers of the same distributed run is allowed (NCCL, Ray); traffic between runs or projects is denied. On Kubernetes this is NetworkPolicy (Cilium or Calico for egress FQDN policies); on single-host Docker it is a per-job network with iptables rules or a sidecar proxy. **Straightforward** on Kubernetes with Cilium, **Substantial engineering** to offer the same guarantees on bare Docker hosts.

## 6. Filesystem and data access

- Jobs never see the host filesystem or a shared `./data` volume (today's compose mounts `./data` and `./models` into every worker because artifacts are paths; that goes away with the object store, d16).
- Inputs and outputs are **object-store URIs** resolved by the control plane from artifact ids. The artifact resolver's "literal path" fallback is removed for jobs (F6); literal external URIs are only accepted through a connector with a credential the user owns.
- Each job receives **short-lived, scoped credentials**: STS-style tokens (AWS STS AssumeRole with session policy, GCS downscoped tokens, MinIO STS/policies) limited to `read` on the input prefixes and `write` on the run's output prefix, expiring with the job. **Straightforward** with MinIO/S3; **Substantial engineering** to do uniformly across clouds.
- Scratch space is per-job, size-limited and wiped on completion.

## 7. Safe model formats

| Format | Executes code on load? | Platform use |
|---|---|---|
| safetensors | No | **Default** for all weights the platform writes |
| `torch.load(..., weights_only=True)` (default since PyTorch 2.6) | No, restricted unpickler for tensors and allowlisted types | Acceptable for state dicts from trusted runs |
| Full pickle (`torch.save(module)`, `weights_only=False`, `.pkl`, joblib) | **Yes** | Only inside sandboxes, only for user-owned files, never in the control plane or in shared serving processes |
| ONNX, `torch.export` `.pt2` archives | Graph, not arbitrary Python (custom ops aside) | Export and serving formats |
| HF repos with `trust_remote_code` | Yes | Disabled by default; per-project opt-in, sandboxed |
| Keras `.keras` (safe mode), TF SavedModel | Mostly no (Lambda layers aside) | Later, if TF/JAX backends arrive |

Required changes to current code (flagged, not done here):

- `core/engines/ml/optimization/optimize.py` quantization branch: replace `torch.save(qmodel, "model.pt")` with saving the quantized **state dict** (safetensors where tensor types allow, otherwise `torch.save(state_dict)` loaded with `weights_only=True`), plus a recipe (`{"method": "dynamic_int8", "modules": [...]}`) that reconstructs the module by re-running `quantize_dynamic` on the base architecture and loading the state dict. Update `evaluate.load_model_any` and `SERVER_PY` to that path and drop `weights_only=False`. Whether quantized packed-parameter tensors serialise through safetensors needs a spike; the `weights_only=True` state-dict route is the fallback. Models trained from Model Studio graphs already use that route (`core/engines/ml/optimization/graph_model.py`, `graph_runtime.load`, 2026-12-18), which shows it works with torch 2.14 dynamic int8.
- Delete or fix legacy `torch.load` calls in `core/optimization/base.py`, `core/features/deployment/onnx.py`, `core/features/deployment/torchserve.py`.
- Imports of third-party checkpoints: scan with a pickle scanner (e.g. ProtectAI `modelscan`, `picklescan`; these are heuristics and can be bypassed, so scanning supplements sandboxing, not replaces it), then convert to safetensors inside a sandbox; only the converted artifact enters the registry.
- MGIR graphs themselves are JSON plus referenced code blobs; custom-code nodes are source text, executed only in jobs (see [d09](d09-graph-ir.md), [d12](d12-codegen-and-sync.md)).

## 8. Secrets management

Current: secrets in `backend/.env` (git-ignored, but baked into images, F4), a placeholder `SECRET_KEY` (F3), and a runtime env-mutation endpoint (F2).

| Option | Pros | Cons |
|---|---|---|
| `.env` files | Simple | Leak into images, logs, backups; no rotation or audit |
| Kubernetes Secrets | Native, mounted as files | Base64 not encryption unless etcd encryption at rest is configured; coarse RBAC |
| HashiCorp Vault / OpenBao | Dynamic secrets, leases, audit log, fine policies | Another stateful service to operate |
| Cloud KMS + secret managers (AWS Secrets Manager, GCP Secret Manager, Azure Key Vault) | Managed, audited | Cloud-specific |
| External Secrets Operator | Syncs any of the above into k8s | Adds an operator |
| SOPS-encrypted files in git | GitOps friendly for platform config | Not for user secrets |

Recommendation:

- **Platform secrets** (DB, object store root keys, OIDC client secret, signing keys): environment-specific secret store (k8s Secrets with encryption at rest + External Secrets from Vault/cloud manager; for laptop mode a local file outside the repo with `0600` permissions). Add `backend/.dockerignore` excluding `.env`; rotate the current keys; remove the default `SECRET_KEY` and fail startup if unset outside dev.
- **User secrets** (HF token, Kaggle key, S3 credentials, cloud provider keys): stored encrypted (envelope encryption with a KMS or Vault transit key) in a `secrets` table scoped to project, write-only through the API (never returned), referenced by name in specs (`secret://project/hf_token`).
- **Injection into jobs**: resolved at job start by the runner, mounted as files in tmpfs (not env vars, which leak into `/proc`, crash dumps and child processes), only the secrets the job spec names, and redacted from logs by the log shipper (exact-value matching).
  As built: the value is not written to a file. It stays in the memory of the process that runs the step (`secrets/runtime.step_secret`), never in its settings or environment, and is replaced by `***` in run messages (`secrets/redaction.py`) and in the logs of the API and the workers (`platform/logging_config.py`).
- Remove `POST /settings/env`; configuration changes go through typed, authorised settings endpoints.

**Straightforward** for the basics; **Substantial engineering** for Vault integration, rotation and log redaction.

## 9. Authentication and authorisation

### 9.1 Authentication

| Option | Notes |
|---|---|
| Built-in username/password | Quick, but we own password storage, MFA, recovery |
| **OIDC with an external IdP** (Keycloak, Authentik, Dex, Auth0, Entra ID, Google) | Standard, SSO, MFA delegated; the API validates JWTs |
| Proxy auth (oauth2-proxy in front) | Fast to add, but the API still needs identity for RBAC |

Recommendation: **OIDC** (authorisation code + PKCE for the SPA; device flow for the CLI), with a bundled Keycloak or Authentik in the self-hosted compose for teams, and a "single local user" mode for laptop use that still issues a token (so code paths are the same). **API tokens** (personal access tokens and project service accounts) for SDK/CI: random, hashed at rest, scoped (`read`, `write`, `run`, `deploy`, `admin`), expiring. The WebSocket/SSE channels authenticate with the same token and are authorised per subscribed resource (today any client can subscribe to any job id). **Straightforward** with FastAPI dependencies.

### 9.2 Authorisation

Model: organisation → projects → resources (datasets, graphs, runs, models, deployments, secrets, compute pools).

| Role (per project) | Can |
|---|---|
| Viewer | Read everything in the project |
| Developer | Create/edit graphs and datasets, launch runs within quota |
| Maintainer | Promote models in the registry, deploy to non-production, manage project secrets |
| Admin | Members, quotas, compute pools, production deploys |
| Org admin | Plugins allowed in the org, isolation policies, billing |

| Option | Fit |
|---|---|
| Hand-written checks in FastAPI dependencies | Fine for RBAC on a fixed hierarchy; recommended first |
| Casbin / Cerbos / OPA | Policy as data; useful when policies become conditional (quotas, environments) |
| OpenFGA / SpiceDB (Zanzibar-style) | Fine-grained sharing (share one dataset with another project) |

Recommendation: start with **RBAC in code with a single `authorize(principal, action, resource)` function** used by every route and by the scheduler; keep it behind an interface so OpenFGA or Cerbos can replace it when cross-project sharing arrives. Every query is project-scoped at the repository layer to prevent IDOR. **Straightforward** first step; **Substantial engineering** for fine-grained sharing.

### 9.3 The UI follows the role (ISS-0231, ISS-0272)

`GET /auth/capabilities` returns, for the project in `X-Project-Id`, the caller's project and platform roles and, per action
(`read`, `write`, `run`, `deploy`, `admin`), whether it is allowed, built from the same `ACTION_ROLE` table the middleware
checks (`auth.action_for` maps each route to one of these actions), so the UI keeps no role table. `usePermissions()`
reads it; `<Can action="write" what="delete a run">` shows its child as is when allowed and otherwise disabled, with a tooltip
naming the role ("Viewers cannot delete a run. It needs the Editor role or above."). `platform` selects the platform role for
the workspace-wide screens (Team, Compute). With authentication off, or while the answer is loading, nothing is
disabled; the server still refuses what the role does not allow. A new write control goes inside a `<Can>`.

## 10. Plugin trust levels

Plugins (d18) contain code. Trust levels decide where that code may run:

| Level | Source | Allowed |
|---|---|---|
| Core | Shipped with the platform | Control plane (manifest + schema rules only) and jobs |
| Verified | Signed by the platform or an org-approved publisher (Sigstore/cosign signatures on wheels or OCI artifacts; provenance attestation) | Jobs; shape/schema rules may run in a sandboxed validation service |
| Org-approved | Installed by an org admin from a private index | Jobs in that org |
| Community / unverified | Any package | Jobs only, highest isolation tier, explicit per-project opt-in, warning in UI |

Principle: **the control plane only reads manifests (JSON)**. Shape rules and schema rules provided as Python by plugins are executed in a sandboxed "validation worker" (warm pool of T1/T2 containers) rather than in the API process; declarative shape rules (expressions in the manifest) can be evaluated in-process. Manifests declare permissions (network egress hosts, GPU, secrets needed) and the UI shows them on install, mobile-app style.

## 11. Supply chain

- **Images**: platform-built base images per framework version (e.g. `runtime-torch2.x-cuda12.x`), pinned by digest, rebuilt on a schedule; minimal (no JDK/Spark unless needed, F12); non-root default user.
- **SBOM** for every image (Syft or BuildKit's SBOM attestations), **vulnerability scanning** (Trivy or Grype) in CI and on admission, signing with cosign, and an admission policy (Kyverno or the sigstore policy-controller) that only runs signed images in multi-tenant clusters.
- **User dependencies**: user `requirements` are built into a derived image by a build service (BuildKit in a sandbox; never on the API host), with lockfiles (`uv` is already used in the repo) and hashes recorded in the run's reproducibility record. A PyPI proxy (devpi/Artifactory/Nexus) gives caching and the option to block known-malicious packages.
- **Deployment images**: the current deployer builds with the backend's pinned torch/transformers versions (good for reproducibility); move the build to the build service and stop giving the API process the Docker socket (F7).
  Done for F7 (ISS-0028): `core/features/deployment/deployer.py` sends every deployment call to the **deploy runner**
  (`python -m backend.core.features.deployment.runner`) when `DEPLOY_RUNNER_URL` is set. The runner is the only process with the
  socket. It requires `Authorization: Bearer <DEPLOY_RUNNER_TOKEN>` (constant-time compare), accepts only model folders
  under `RUNTIME_PATH`, UUID-like deployment ids, loopback or all-interfaces binds and at most 8 replicas, chooses the
  build-context folder itself, and builds only the platform's own Dockerfile. Progress is streamed back as NDJSON.
  Compose runs it on the stack's network, unpublished, with `var/` read-only except `var/data/deployments`. Model
  servers join a separate `models` network (`DEPLOY_NETWORK`) shared only with the runner, which health-checks them
  there by container name; their ports are published on 127.0.0.1 (ISS-0049). An earlier version used the host network
  and the docker0 address, which host firewalls such as ufw blocked. Without the setting the API uses Docker directly (development).
  Stacks that share one Docker daemon (prod and dev on a server) set different `DEPLOY_STACK` names: model containers,
  images and rollout networks carry it as the `modelwright.stack` label, and the deployer lists, restarts, upgrades and
  removes only containers with its own value. Containers without the label (made before the setting) belong to the stack
  that leaves it empty (ISS-0488).

**Straightforward** individually; **Substantial engineering** as a pipeline.

## 12. Deployed endpoints

- Private by default: bind to the internal network; expose through an API gateway with per-deployment API keys or OIDC, TLS, rate limits and request size limits.
- Containers run with T1 hardening (non-root, read-only rootfs, dropped capabilities); the model loads from safetensors (section 7).
- Per-endpoint request logging with retention controls (inputs may be PII).
- LLM endpoints: input/output limits, optional content filters; prompt injection is an application concern, documented rather than solved.

## 13. Audit logging

Append-only audit events for: sign-in, token creation, role changes, secret create/read-by-job/delete, plugin install, dataset import/export/delete, run launch/stop, model promotion, deployment create/delete, isolation-policy changes. Store in Postgres (partitioned, immutable via permissions) and ship to an external sink (SIEM, object-store WORM bucket) for tamper evidence. Each event: actor, action, resource, project, time, source IP, request id, outcome. **Straightforward**.

## 14. Data privacy and PII

- Dataset-level classification (`public`, `internal`, `confidential`, `pii`) set on import; `pii` datasets cannot be exported or used in jobs with internet egress without an admin override.
- PII detection node (text: Presidio-style recognisers; images: face/licence-plate detectors as an optional plugin) producing a report and optional redaction transform ([d11](d11-data-pipeline-architecture.md)).
- Encryption at rest (object store SSE, Postgres disk encryption) and in transit (TLS everywhere, including Redis and internal gRPC/HTTP).
- Retention and deletion: deleting a dataset must remove blobs not referenced by other versions and propagate a "derived from deleted data" flag to models trained on it (lineage from d16). Right-to-erasure inside trained weights is an open problem (machine unlearning: **Research**).
- Federated learning ([d13](d13-training-execution.md)) is the route for data that cannot leave a site; secure aggregation and differential privacy are options there, with known utility costs.

## 15. Scrapers and third-party content

Verified: the live `web` scraper checks robots.txt, rate-limits per scraper (`requests_per_second`, default exposed in the stage catalog), caps concurrency, retries with backoff on 429/5xx and identifies itself with a descriptive User-Agent. API-based sources (Wikipedia, arXiv, Gutendex, Open Library) are accessed through their APIs with the same client. Gaps: SSRF (F11), no global per-domain rate limit across concurrent jobs (two jobs can hit one site at twice the rate; fix with a Redis token bucket keyed by domain), no licence capture per document, and the legacy spoofing scraper. Store the licence/terms hint and retrieval timestamp per document so downstream users can filter by licence.

## 16. Rate limiting and abuse

Per-token and per-IP limits on the API (e.g. a Redis-backed limiter in FastAPI middleware), stricter limits on expensive endpoints (previews, validation, uploads), upload size limits with streaming to the object store (F10), and per-project quotas on concurrent runs, GPU-hours and storage enforced by the scheduler ([d15](d15-scheduling-and-recovery.md)).

## 17. Classification summary

| Capability | Class |
|---|---|
| Fix F1–F12 (auth, remove env endpoint, `.dockerignore`, safetensors, URIs instead of paths, deployer off the API host, Redis auth/TLS, upload limits, SSRF blocking, image hygiene) | Straightforward |
| OIDC + RBAC + API tokens + audit log | Straightforward |
| T1 hardened containers for all user code | Straightforward |
| Scoped short-lived object-store credentials | Straightforward (MinIO/S3); Substantial across clouds |
| Egress proxy with per-project policy | Substantial engineering |
| gVisor/Kata runtime classes with GPU support | Substantial engineering |
| Supply-chain pipeline (SBOM, scan, sign, admission) | Substantial engineering |
| Plugin signing and trust levels | Substantial engineering |
| Safe multi-tenant sharing of GPUs between hostile tenants | Research / vendor-dependent |
| Unlearning PII from trained weights | Research |

## 18. Decisions for other documents

- Runner agents, not the API, create containers; the API holds no Docker socket ([d14](d14-distributed-orchestration.md), [d15](d15-scheduling-and-recovery.md)).
- All artifact references are ids/URIs into the object store, never host paths ([d16](d16-storage-and-experiments.md)).
- Weights are safetensors by default; pickle only inside sandboxes ([d12](d12-codegen-and-sync.md), [d13](d13-training-execution.md)).
- Plugin manifests are declarative; plugin Python never runs in the control plane ([d18](d18-api-and-plugins.md)).
- Phase 0 of the roadmap includes F1–F12 ([d19](d19-mvp-and-roadmap.md)).
