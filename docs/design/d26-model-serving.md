# D26: Model serving: live logs, access and limits, GPU, runtimes and testing with datasets

Purpose: decide how a deployed model is watched (logs), protected (API keys per user, rate limits, throttling), placed
(GPU), served (FastAPI or vLLM, an OpenAI-compatible API, one request and error shape) and tried from the UI with the
project's own data, before any code.

Status: design (2026-12-22); phase 3 (live logs, §4) is built (ISS-0546) and phase 4 (§5) is built with the changes in §5.8 (ISS-0548). Agreed with the user the same day as phases 3 to 6 of the runs, logs and serving plan.
Phases 1 (Validate and Run, ISS-0538, #279) and 2 (Runs at the top level and Logs links, ISS-0539, #283) are separate.
Phases 5 and 6 are not built yet. Open questions are in §10; the defaults below apply until they are answered.

It builds on [D16](d16-storage-and-experiments.md) (artifact store), [D17](d17-security-and-isolation.md) (secrets,
isolation, roles), [D21](d21-screen-api-contracts.md) (Deployments, Monitoring and Rollouts screens) and
[D23](d23-compute-nodes-and-workers.md) (GPU placement).

---

## 1. Scope

In: deployments the platform runs itself (local Docker, the deploy runner, Kubernetes) and what the Deployments screen
shows for cloud targets.

Out (for now): autoscaling, multi-model servers, Triton or TorchServe, request tracing across services, and a shared
(cluster-wide) rate limit; see §9.

## 2. What exists

| Piece | Where | State |
|---|---|---|
| Deployment stage config | `core/engines/ml/serving/config.py` (`DeploymentConfig`) | Replicas (1 to 8), memory, CPUs, bind address, `require_api_key`, Kubernetes and cloud settings. `serving_framework` is a free string nobody reads |
| Docker deploy | `serving/deploy.py` `deploy_model` | Builds one image per deployment, runs N containers (`restart_policy unless-stopped`), waits for `/health`, reads `/info`. Progress goes to the step's run log through `report` |
| Deployer | `features/deployment/deployer.py` (`Deployer`, `LocalDeployer`, `RunnerDeployer`) | Deploy, list, remove, restart, candidates, upgrade, Kubernetes pods, `call_model`. The runner (`deployment/runner.py`) streams progress for long calls |
| Model servers | `runtime/serving_app.py` and one `runtime/served_*.py` per model format; `serving/images.py` | FastAPI. Text: `/generate`, `/fill-mask`, `/predict`; graph and estimator: `/predict`; VLM: `/caption`, `/predict`. Each defines its own request models and error replies |
| Image | the four `*DOCKERFILE` templates | `python:3.12-slim`, **CPU PyTorch** (`--index-url .../whl/cpu`), versions pinned to the host's |
| API key | `stages/deployment.py` `_new_api_key`, servers' middleware | One random key per deployment, written to a file beside the deployment and passed as `API_KEY`; checked on every route but `/health`. No rotation, no second key, no revocation |
| Metrics and rollouts | `serving/metrics.py` (copied into every image as `server_metrics.py`) | Request, error and latency counters, class counts, `GET /metrics`, the rollout traffic split (`PUT /_routing`). The collector fills `deployment_metric_buckets`; drift and alerts exist |
| Try it | `POST /deployments/{id}/predict`, `pages/Deployments/TryIt.jsx` | The backend calls the model with the deployment's key. Input: a chosen file (image) or pasted JSON |
| Container logs | `deploy.py` `wait_healthy` | Only the last 30 lines, to explain a failed start. No endpoint, no streaming |
| Actions | Deployments screen | Restart, Remove (stops and deletes the containers), Upgrade, Roll out. No Stop that keeps the deployment. Kubernetes deployments are removed with `kubectl` |
| Cloud targets | `serving/cloud/`, `plugins/modelwright-cloud` | SageMaker, Azure ML, Vertex AI, Hugging Face. They run our image (SageMaker, Vertex, Azure) or the provider's server (Hugging Face) |

> As built (B6, ISS-0588): graph language and text models. A causal graph language model (`spec.kind
> language_model`) serves `POST /generate` (`prompt`, `max_new_tokens` up to `MAX_NEW_TOKENS`, `temperature` with 0 =
> greedy, `top_k` with 0 = all, `seed`) through `GraphModel.generate`, which feeds the last `block_size` tokens and stops
> at end of text; a masked one has no endpoint yet. A text classifier (`spec.kind text`) takes `{"texts": [...]}` on
> `/predict`. `/info` lists the model's endpoints and `block_size`. The runtime encodes text with its own `TextCodec`
> (UTF-8 bytes, or `tokenizer/tokenizer.json` through the `tokenizers` library, which the image installs, pinned to the
> host, only when the model carries a tokenizer), so the image still has no `transformers` and no `backend` code. int8
> works for Transformer layers (ISS-0589).
>
> Encoder-decoder graphs (C3, ISS-0593): a `seq2seq` model serves `POST /generate` with the source as `prompt`,
> decoded greedily (`"decoding": "greedy"`; temperature and top-k are not used). `GraphModel.translate` encodes the
> source once: the program records in `spec.encoder_modules` the layers fed by the source alone, and `EncodeOnce`
> caches their outputs for the whole decode while the decoder runs once per token. A model with a picture or several
> sources takes them by field in `record` instead of `prompt` (`GraphModel.answer`; `/info` lists the fields). Records models (C1) take
> `{"records": [...]}` on `/predict`, image fields base64, and `/info` lists their `fields`. ONNX export is refused
> for records, seq2seq and language graphs (it takes one float input).

## 3. Decisions

1. **One place for serving policy.** API keys, rate limits, throttling, body limits, CORS and input logging are
   enforced in `serving/metrics.py`, which every image already installs (`server_metrics.install(app)`). The four
   servers keep their model code; none of them grows its own policy code.
2. **Policy is a file, not the image.** The container reads `/app/policy/policy.json` (mounted read-only; a Kubernetes
   Secret) and reloads it when it changes. Keys and limits change without a rebuild or a restart.
3. **Keys are per user and hashed.** The platform stores only a hash and a prefix; the key is shown once.
4. **Limits are per container** (in memory). With N replicas the effective limit is N times the setting; the UI says
   so. A shared limit (Redis) is §9.
5. **Stored inputs go to the artifact store** as daily JSONL files, sampled, with a retention period. Off by default.
6. **GPU is an image variant, not a flag.** A GPU deployment builds from a CUDA base with the CUDA PyTorch wheel and
   asks Docker for devices; the server moves the model to `cuda`.
7. **A runtime is a registry entry** (`serving/runtimes.py`, the pattern of `ml/backends.py`): `fastapi` (today's
   servers) and `vllm` (text generation, GPU only). `GET /deployment/frameworks` lists the registry.
8. **One request envelope and one error shape** for every server, with today's bodies still accepted.

## 4. Phase 3: live logs

### 4.1 What the user sees

A **Live logs** button on the deployment page opens a panel that streams, in order:

1. **Starting:** the deployment step's run log (image build, container start, health wait), from `step_logs`. These
   lines exist today.
2. **Running:** each replica's stdout and stderr (uvicorn's request lines, model warnings), followed live.

A badge shows `Starting` or `Live`. A replica selector picks one container (default: all, each line prefixed with its
replica). Pause scrolling, wrap, search, and download, as on the run Logs screen (reuse `pages/Runs/LogViewer`).

### 4.2 API

`GET /deployment/deployments/{id}/logs?replica=&tail=200&follow=true` returns Server-Sent Events: `phase`
(`startup`, then `live`), `line` (`{source: "startup" | "container", replica, at, level, text}`) and `notice` (the
output cannot be read here). It ends when the client closes it or, with `follow=false`, after the lines that exist; a
`: keep-alive` comment every 15 s keeps proxies from closing it. Role: `read` in the deployment's project. As built:
no `since` parameter, and `follow=false` also answers as a stream.

### 4.3 Backend

- `Deployer.logs(deployment_id, replica, since, tail, follow) -> Iterator[LogLine]`:
  - `LocalDeployer`: `container.logs(stream=True, follow=..., timestamps=True, since=..., tail=...)`, one thread per
    replica, merged by time.
  - `RunnerDeployer`: a new runner route `GET /deployments/{id}/logs` streaming the same lines (the runner already
    streams progress with `_stream`).
  - Kubernetes: `kubectl logs -f` per pod through the runner (or the Kubernetes client), label selector of the
    deployment.
- Cloud targets: a `CloudTarget.logs()` method, optional. SageMaker reads CloudWatch, Azure ML the endpoint's logs API,
  Vertex AI Cloud Logging, Hugging Face the endpoint logs API. As built (ISS-0547): SageMaker (`filter_log_events` on
  `/aws/sagemaker/Endpoints/<name>`), Azure ML (`online_deployments.get_logs`, the last lines, no times) and Vertex AI
  (Cloud Logging `entries:list` by endpoint id, which needs the Logs Viewer role). The stream polls every 10 s from the
  newest time given (`CloudLogFollower` drops repeats; for Azure, the overlap with the previous read); the credentials
  are read once per stream. Hugging Face has no reader yet (its logs route could not be confirmed): the stream ends
  with a `notice`, not a 501, so the startup log still shows. Not run against live accounts (as ISS-0197).
- Lines are not stored by the platform (Docker keeps them while the container exists). Download takes what Docker has.

### 4.4 Tests

A fake Docker client yielding log chunks; SSE framing and the merge order; replica filter; follow ends when the client
disconnects; 501 for a cloud target without logs; project scope.

## 5. Phase 4: serving configuration, per-user keys, GPU, Stop and Start

### 5.1 Config (new fields of `DeploymentConfig`, shown by the stage catalog)

| Field | Default | Limits | Notes |
|---|---|---|---|
| `gpu` | false | | Docker `device_requests`; Kubernetes `nvidia.com/gpu` |
| `gpu_count` | 1 | 1 to 8 | |
| `gpu_device_ids` | "" | | e.g. `0,2`; empty = any |
| `rate_limit_per_minute` | 0 (off) | 0 to 100 000 | per key, or per client address without keys |
| `rate_limit_burst` | 20 | 1 to 10 000 | token bucket size |
| `max_concurrent` | 0 (off) | 0 to 1 000 | requests running at once per replica |
| `queue_limit` | 32 | 0 to 10 000 | waiting requests beyond `max_concurrent`; more answer 503 |
| `request_timeout_s` | 60 | 1 to 3 600 | 504 after it |
| `max_body_mb` | 10 | 1 to 512 | 413 above it |
| `cors_origins` | [] | | empty = no CORS headers |
| `store_inputs` | false | | §5.4 |
| `store_inputs_sample_rate` | 0.1 | 0.0 to 1.0 | |
| `store_inputs_retention_days` | 30 | 1 to 365 | |
| `schema_mode` | `task` | `task`, `custom` | §6.3 |
| `custom_schema` | {} | | JSON Schema subset, validated |

The policy fields are written to `policy.json` at deploy time and can be changed later from the deployment page
(`PATCH /deployments/{id}/policy`, role `deploy`), which rewrites the file; the containers reload it.

### 5.2 Per-user API keys

- Table `deployment_keys`: id, project_id, deployment_id, user_id, name, prefix (first 8 characters), hash (SHA-256 of
  the key), rate_limit_per_minute (optional override), created_at, expires_at, last_used_at, revoked_at. An Alembic
  revision adds it.
- Routes, under `/deployments/{id}/keys`: list (own keys; all for an admin), create (returns the key once), revoke.
  Create and revoke are audited (`audit_events`). Role: `deploy` to create, any member to list their own.
- The container holds only hashes (in `policy.json`). `server_metrics` checks `X-API-Key` or the bearer token against
  them, records the key id for metrics and limits, and updates `last_used_at` through the metrics the collector reads
  (no write path from the container to the platform).
- Migration: a deployment's existing single key becomes a row named "deployment key" owned by whoever deployed it, so
  clients keep working.
- `require_api_key` stays: with it off, no key is checked and limits apply per client address.

### 5.3 Rate limits and throttling

In `server_metrics`, before the route: body size (413), key (401), token bucket per key (429 with `Retry-After`),
then a semaphore of `max_concurrent` with a bounded wait queue (503 when full) and `request_timeout_s` (504). `/health`,
`/metrics` and `/_routing` are exempt. Counters for 401, 413, 429, 503 and 504 join `/metrics`, so Monitoring shows them.

### 5.4 Stored inputs

With `store_inputs` on, `server_metrics` samples requests and keeps their bodies in a bounded in-memory buffer; the
collector, which already polls `/metrics`, also drains `GET /_inputs` and writes
`deployments/{id}/inputs/YYYY-MM-DD.jsonl` to the artifact store. A daily job deletes files past the retention. The
deployment page says that inputs are stored and for how long. Drift (graph models) keeps using aggregate statistics.

### 5.5 GPU

- Image: a `*_GPU_DOCKERFILE` variant per server from `nvidia/cuda:<runtime>-runtime-ubuntu22.04` with Python 3.12
  and the CUDA PyTorch wheel matching the host's torch version. The CPU image is unchanged.
- Container: `device_requests=[DeviceRequest(count=gpu_count or device_ids, capabilities=[["gpu"]])]`. Kubernetes:
  `resources.limits["nvidia.com/gpu"]`.
- Server: `DEVICE=cuda` in the environment; the servers load the model on it (they assume CPU today).
- The stage refuses `gpu` when the Docker daemon has no NVIDIA runtime (checked at deploy time, clear message).
- Placement on a host's GPUs follows D23 later; for now `gpu_device_ids` pins them.

### 5.6 Stop and Start

`POST /deployments/{id}/stop` stops the containers and keeps them, the image and the keys; status `stopped` (already
in `DeploymentSummary`). `POST /deployments/{id}/start` starts them and waits for health. Kubernetes: scale to 0 and
back. Cloud: delete and recreate the endpoint is too slow to call "start", so Stop is not offered there. Role:
`deploy`. Restart and Remove are unchanged.

### 5.7 Tests

Policy file round trip and reload; each limit's status code (fake clock for the bucket); key hash check, revoke takes
effect on reload; migration of the single key; `device_requests` passed for GPU and refused without the runtime; Stop
and Start with a fake Docker client; audit events.

### 5.8 As built (ISS-0548)

What differs from §5.1 to §5.7:

- **Policy transport:** not a mounted `policy.json`. The container reads `POLICY_JSON` from its environment (a Kubernetes
  Secret on Kubernetes) and the platform replaces the policy while it runs with `PUT /_policy` (the routing token, like
  `/_routing`), so no volume is needed and the deploy runner needs no shared folder. A container that restarts starts
  from its deploy-time policy; the platform pushes the per-user keys again after Restart, Start and when the collector
  sees Docker restart a container. `require_key` in the policy makes it refuse everything until then, never accept more.
- **Keys:** the deployment's own key (`require_api_key`) stays and is key id `deployment`, so no migration row is made.
  Per-user keys are available on deployments made with `require_api_key` on (the container must already check keys).
  `GET /metrics` still needs a key; the collector uses the deployment's own key. Last use is recorded from the
  `keys` section of `/metrics`. An admin sees and revokes every key; anyone with the deploy role creates their own.
- **Limits** are per container, in memory, as designed; the builder says so next to the rate limit.
- **Stored inputs** are daily files under the platform host's deployments folder (ISS-0549), listed at
  `GET /deployments/{id}/inputs`.
- **GPU:** the image takes the default PyTorch wheels (they carry the CUDA libraries; the driver comes from the NVIDIA
  runtime), not an `nvidia/cuda` base. Language, graph and vision-language servers move the model and the inputs to
  `DEVICE`; scikit-learn models, graph models exported to ONNX (CPU provider) and int8 models are refused a GPU
  (ISS-0550). The deploy checks for the NVIDIA runtime first.
- **Stop and Start:** Docker containers are stopped and started; a Kubernetes deployment whose manifests were applied
  is scaled to 0 and back to its replicas with `kubectl scale` (Start waits on `kubectl rollout status`, then the keys
  are pushed), through the deploy runner when one is configured (`POST /deployments/{id}/scale`). The detail reads the
  pods for the status (stopped, healthy, degraded); the list still does not ask the cluster. A cloud endpoint has no
  Stop: deleting and recreating it is Remove and deploy (ISS-0551).
- **Changing the policy** (ISS-0552): `PATCH /deployments/{id}/policy` (deploy role, audited as
  `deployment_policy_changed`) takes any of the limits, `cors_origins`, `store_inputs`, `store_inputs_sample_rate` and
  `store_inputs_retention_days` (`EDITABLE_POLICY_FIELDS`), checks them against `DeploymentConfig`, keeps them in the
  `deployment_policies` table (migration 0035; the run keeps what it ran with) and pushes the policy with the keys.
  `Deployments` merges the kept settings into the step wherever it is read, so restarts, Start, the collector's push
  after Docker restarts a container (now also without keys) and the stored-input sweep use them. The deployment detail
  returns `policy`; the Access dialog on the Deployments screen renders the deployment stage's own catalog fields for
  it. A cloud endpoint has no policy (the provider's limits apply).

## 6. Phase 5: runtimes, OpenAI-compatible API, one request and error shape

### 6.1 Runtime registry

`serving/runtimes.py`: `Runtime(id, label, tasks, needs_gpu, available, reason, build_context, health_path)`.
`fastapi` wraps today's servers; `vllm` serves text generation. Unavailable ones show as "coming soon" with the
reason. `serving_framework` becomes `runtime` (the old field is read as an alias).

### 6.2 vLLM

- Image `vllm/vllm-openai:<version>` with the model folder mounted or copied; GPU required (§5.5).
- vLLM's own `/v1/chat/completions` and `/v1/completions`, plus `/health`. A small sidecar entry point adds
  `server_metrics` (keys, limits, metrics) in front, so §5 applies the same way.
- Settings: `max_model_len`, `gpu_memory_utilization`, `tensor_parallel_size` (≤ `gpu_count`), `dtype`.
- Only text-generation models (causal LM folders) are offered; others say why not.

### 6.3 One request and error shape

- Request: `{"inputs": <one item or a list>, "parameters": {...}}`. Text generation parameters: `max_new_tokens`,
  `temperature`, `top_p`, `stop`. Tabular inputs: an object per row. Images: base64 or a URL (URLs fetched by the
  server only when `allow_urls` is set).
- Response: `{"outputs": [...], "model": {"name", "version"}, "usage": {...}, "request_id", "latency_ms"}`.
- Error: `{"error": {"code", "message", "request_id"}}` with 400, 401, 413, 429, 503, 504 and 500.
- Today's bodies (`{"prompt": ...}`, `{"text": ...}`, `{"rows": ...}`) keep working: the servers accept both, and
  `/info` says which they accept.
- `GET /info` returns the JSON Schema of the request. `schema_mode: custom` replaces it with the user's (field names,
  defaults, limits); the server validates against it.
- The FastAPI text server adds `/v1/chat/completions` and `/v1/completions` (streaming with SSE) on top of
  `generate`, so clients written for OpenAI work with either runtime.

### 6.4 Tests

Registry availability; old and new bodies give the same outputs; error shape for each code; OpenAI routes, streaming
included, against a tiny model; custom schema validation; vLLM image build context (no GPU needed to test the files).

### 6.5 As built: vLLM (D27 step 3)

- `serving/runtimes.py` holds only the runtimes of plugins (`ServingRuntime`, kind `serving_runtime`); the built-in
  servers stay as they are, and the setting keeps its name `serving_framework` (`docker` or `vllm`).
- `plugins/modelwright-serving-pro` builds on vLLM's own image with the model copied in. Its `server.py` runs vLLM on a port
  inside the container and passes requests on behind `server_metrics`, so keys, limits, logs and metrics (§5) are shared.
  It answers `/v1/chat/completions` and `/v1/completions` (streaming), `/generate`, `/predict`, `/info` and `/health` (503
  while the model loads).
- Settings: `serving_max_length`, `serving_gpu_share`, `serving_dtype`; `gpu_count` is vLLM's tensor parallel size.
- A step that asks for vLLM without a GPU, with less than 8 GB of memory (vLLM alone takes 2) or on a managed cloud is
  refused before the run starts (`job_builder`). A model it cannot serve is refused before the image is built.
- Not built: rollouts to a vLLM candidate (refused), and §6.3 and the OpenAI routes for the FastAPI servers.
- Checked on one RTX A6000 with a small GPT-2 trained in the platform. Not checked: several GPUs, Kubernetes, large models.

## 7. Phase 6: test a deployment with the project's data

- Try it gets a **Dataset** source beside the file and JSON sources: pick a dataset of the project, a split, N rows
  (first N or random with a seed), and map dataset columns to the request fields from `/info` (pre-filled where names
  match).
- `POST /deployments/{id}/try-dataset` (role `read`): the backend reads the rows (datasets API, project-scoped), sends
  them through the existing proxy one by one or as one batch, and returns per row: input, output, latency, error.
  Maximum 100 rows per call.
- The result table shows the label column beside the prediction when the dataset has one, and the share that matches.

## 8. Order and size

| Phase | PR | Depends on |
|---|---|---|
| 3 Live logs | one | none |
| 4 Config, keys, limits, GPU, Stop/Start | one (lettered commits: a config and policy file, b keys, c limits, d stored inputs, e GPU, f Stop/Start) | none |
| 5 Runtimes, vLLM, OpenAI API, envelope | one | 4 (GPU, policy layer) |
| 6 Try it with a dataset | one | 5 for the schema from `/info`; works with today's `/info` meanwhile |

## 9. Later

A shared rate limit across replicas (Redis, where the deployment can reach it); autoscaling on queue length; Triton;
request tracing; per-route limits; storing outputs beside inputs.

## 10. Open questions

1. Should a project admin see and revoke every user's keys (default: yes), and can a user with `read` create a key for
   themselves (default: no, `deploy` needed)?
2. Default rate limit for a new deployment: off (default) or a conservative value such as 600 per minute?
3. Which CUDA version for the GPU image (default: the one matching the host's torch build)?
4. Cloud log readers: all four providers in phase 3, or only SageMaker first (default: all that have an SDK installed,
   others "not available")?
