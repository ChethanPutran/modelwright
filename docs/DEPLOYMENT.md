# Deploying models

The deployment stage serves a model produced by training, fine-tuning or optimization. Pick the target in the stage's
**Target** setting:

| Target | What it does | Needs |
|---|---|---|
| `local` | Builds the model server image and runs it as container(s) on this machine's Docker | Docker |
| `kubernetes` | Builds the image (optionally pushes it) and writes a Deployment, Service and Secret; `kubectl apply` when asked | Docker; `kubectl` to apply |
| `aws_sagemaker` | Pushes the image to ECR and runs it on a SageMaker real-time endpoint | Docker, `boto3` (installed), an ECR repository, an execution role |
| `azure_ml` | Pushes the image to an Azure Container Registry and runs it on a managed online endpoint | Docker, `azure-ai-ml` and `azure-identity`, a workspace |
| `gcp_vertex_ai` | Pushes the image to Artifact Registry, uploads it as a Vertex model and deploys it to an endpoint | Docker, `google-cloud-aiplatform`, a project |
| `hf_inference_endpoints` | Uploads the model to a private Hub repository and serves it on a Hugging Face Inference Endpoint | `huggingface_hub` (installed), a token with write access |

The last four are in the `cloud` plugin: install it on the Plugins screen, or with `--extra plugin-cloud`. Without it
they are listed in the form as unavailable.

The model server image is the same everywhere: `GET /health`, `GET /info`, `POST /predict` (every model),
`POST /generate` or `POST /fill-mask` (language models). A graph model trained on audio clips (spectrograms from the
featurize stage) also takes base64 WAV clips on `/predict` (`{"audio": [...]}`, up to `MAX_CLIPS`, 16) and turns them
into spectrograms with the featurize stage's settings and code.
A graph model trained on video frames also takes
`{"clips": [[base64 frame, ...], ...]}` on `/predict` and answers one prediction per clip, the mean of its frames' class
probabilities (`MAX_IMAGES` frames in all). A clip model (a graph with 3D components, trained on clips) takes only `clips`: it picks its
number of frames evenly from each clip (`MAX_VIDEO_CLIPS`, 8, clips and `MAX_FRAMES`, 512, frames per request). The Deployments screen shows every deployment, its status,
a usage snippet, **Try it** and delete (`DELETE /api/v1/deployment/deployments/{id}`).

## The documentation in the web app's image

The frontend image also holds the documentation site, which nginx serves at `/docs/` without sign-in. Compose builds it from
`docs/` and `mkdocs.yml`; by hand, pass the repository root as a second build context:

```bash
docker build --build-context repo=. -t modelwright-frontend frontend
```

Fonts and the diagram library load from public hosts, so without internet access the diagrams show as text. To change the
documentation on a running server, build the image again: `docker compose up -d --build --no-deps frontend`.

## Plugins in the platform's images

The first-party plugins (`plugins/`: the Polars and Spark data-pipeline frameworks, the web-text steps, reinforcement learning) are not in
the default backend image. Name the ones you want in the `PLUGINS` build argument (space-separated: `polars`, `spark`,
`web-text`, `rl`, `robotics`, `sciml`, `onnx`, `graph`, `3d`, `timeseries`, `audio`, `video`, `vision`, `generative`, `llm`, `scrapers`, `hubs`, `labeling`, `datagen`, `cloud`, `distributed`, `mlflow`, `serving-pro`, `boosting`, `federated`, `classroom`, `assistant`, `automations`) and pass the plugins folder as a second build context; `spark` also installs Java:

```bash
PLUGINS="polars web-text" DEPLOY_RUNNER_TOKEN=... docker compose up --build      # Compose: the API and workers
docker build --build-arg PLUGINS="polars spark web-text" --build-context plugins=plugins -t modelwright-backend backend
```

The image installs them through the backend's `plugin-<name>` extras, so they are pinned by `uv.lock`. A plugin named
without the build context stops the build with the reason. Compose installs `onnx`, `graph`, `3d`, `timeseries`, `audio`, `video`, `vision`, `generative`, `llm`, `scrapers`, `hubs`, `labeling`, `datagen`, `cloud`, `federated`, `classroom` and `automations` unless you set `PLUGINS`;
when you set it, name them too if you want them. The plain `docker build` image has no plugins. The registry also has `ghcr.io/<owner>/modelwright-backend`
with the suffix `-plugins` (for example `:main-plugins`), which has all of them.

Without Docker, `uv sync --extra cpu --extra common` installs the plugins most people want (`generative`, `vision`,
`audio`, `video`, `graph`, `llm`, `scrapers`, `hubs`, `datagen`, `onnx`), as `scripts/start_backend.sh` does. For a small
install leave `common` out and name only the `plugin-<name>` extras you need.

An admin can also install a first-party plugin on the Plugins screen of a running server, in Docker too. It goes to
`RUNTIME_PATH/plugin_packages/<name>` (the `var` volume in Docker, so it outlives the container), and the workers that
share that folder load it with their next step. Only the plugins that ship with the platform can be named; their code
comes from the platform's own `plugins/` folder and the packages they need from the package index, at `uv.lock`'s
versions. The backend image has the plugins' source when it is built with the `plugins` build context, as Compose does.
Set `PLUGINS_INSTALL=false` to turn this off; plugins installed this way are then not loaded either. Spark's Java is
not a Python package, so in Docker use the `PLUGINS` build argument for it.

## Email

With a mail server set, **Invite…** and **Resend** on the Team screen email the invite link. Without one, or when the
server refuses the message, the screen shows the link to copy. Put these in the stack's `.env` and run
`docker compose up -d`:

```
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_SECURITY=starttls        # tls for port 465
SMTP_USERNAME=you@gmail.com
SMTP_PASSWORD=                # never your normal password: Gmail needs an app password (2-step verification on)
MAIL_FROM=                    # e.g. Modelwright <you@gmail.com>; empty = the user name
```

The link carries the address the admin's browser is on, so send invites from the public address, not `localhost`.

## Two stacks on one Docker host

When prod and dev (or any two stacks) share a Docker daemon, give them different `DEPLOY_STACK` values in their `.env`
(and different `DEPLOY_NETWORK` names and host ports). Each deployer then lists, restarts, upgrades and removes only the
model containers labelled with its own stack name. Model containers made before the setting have no stack label: they
stay with the stack that leaves `DEPLOY_STACK` empty, so set the name on the other stack (ISS-0488).

## Upgrading a stack from before the rename to Modelwright

Model containers and images are now `modelwright.deployment` / `modelwright/model-*`; containers labelled
`llm-platform.deployment` and `llm-platform/model-*` images are still listed, managed and removed. Two defaults changed
and hold data, so an existing stack keeps its old values in its `.env` (ISS-0489):

- `S3_BUCKET=llm-platform`: the object-store bucket with the stack's stored step outputs.
- `DEPLOY_NETWORK=llm-platform-models`: the network the running model containers are on.

Saved browser state (`llmPlatform.*` keys) moves to `modelwright.*` on the first page load. The WebSocket subprotocol
`llm-platform.bearer` and the OIDC role prefix `llm-platform:` are still accepted.

## Seeding a deployment on the Compose stack

`docker compose exec backend python -m backend.seed --deploy` trains the demo model on the workers, builds the model
image and starts a container through the deploy runner (`DEPLOY_RUNNER_URL` is set in the backend container). Keep the
backend, coordinator, deploy runner and at least one worker running; do not stop the backend for it. Both the API and
the seed process open `var/runs.db`; SQLite is in WAL mode with a busy timeout, so they share it. Use
`ORCHESTRATION_BACKEND=local` only when no worker is running. The demo traffic (70 predictions, for the drift score) goes through the same path as Try it, so it reaches the container from inside the stack; the seed stops with an error if none of the requests succeeds (ISS-0353). Check with
`docker ps --filter label=modelwright.deployment` (`llm-platform.deployment` for containers from before the rename) and `GET /api/v1/deployment/deployments`.

## Running as containers: one machine or several

| Shape | Command |
|---|---|
| One machine, CPU only | `docker compose up --build` |
| One machine, one or several GPUs | `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build` |
| The server of several machines | add `-f docker-compose.remote.yml` to either command above |
| Each further machine, CPU only | `docker compose -f docker-compose.worker.yml up --build` |
| Each further machine with GPUs | `docker compose -f docker-compose.worker.yml -f docker-compose.worker-gpu.yml up --build` |

Each file says at its top which variables it needs. With several GPUs, either one step uses them all (its processes are
set under Distributed), or the node agent (`--profile agent`) runs one worker for each according to the plan on the
Compute screen. A GPU host needs an NVIDIA driver and the NVIDIA Container Toolkit.

Deployment steps are placed only on a worker that reaches Docker or a deploy runner, so not on a joined machine. The CPU shapes have been run with real containers (the
second machine simulated on one host); the GPU files have only been checked for validity, not run.

## Machines that join the Compose stack

Register Machine (Compute) gives a join command with the Redis address workers use. On Compose the server's own
`REDIS_URL` is `redis://redis:6379/0`, a name only the stack's containers resolve, and Redis is not published, so a
machine elsewhere cannot use it (ISS-0487). `docker-compose.remote.yml` gives Redis a password, publishes it and the
object store on `BIND_ADDRESS`, and puts that address in the join command:

```bash
BIND_ADDRESS=10.0.0.5 REDIS_PASSWORD=$(openssl rand -hex 24) docker compose \
  -f docker-compose.yml -f docker-compose.remote.yml up --build
```

Keep the password for later starts. Publish only on a network the machines share (a VPN or a firewall rule), never on
the open internet. On the new machine, take `REDIS_URL` and `MW_JOIN_TOKEN` from the join command, add the object
store's address and keys, and start `docker-compose.worker.yml` from a checkout of the same version. Or install the
`mw-worker` package there instead (`modelwright-worker/README.md`).

## Cloud targets

They are the plugin `plugins/modelwright-cloud` (one module per provider behind `base.CloudTarget` of
`backend/src/backend/core/engines/ml/serving/cloud/`: push the artifact, create or update the endpoint, status, invoke,
delete). A deployment made with one stays listed without the plugin, but its status, Try it, logs and delete are refused
with the plugin to install: **delete the endpoints you no longer need before you remove it**, the provider keeps billing
them. The stage waits until
the endpoint serves (`cloud_wait_minutes`, default 30) and can be stopped while it waits; a stopped deployment may
still finish on the provider's side, so delete it from the Deployments screen.

**These targets have been tested against faked providers only** (`backend/tests/cloud/test_cloud_targets.py`).
No call has been made to a live AWS, Azure, Google Cloud or Hugging Face account (ISS-0197). Try one with a small
model and a cheap instance type first.

### Optional packages

The Azure and Vertex AI SDKs are not installed with the plugin. Until they are installed on the API and every
worker, the target is listed as unavailable, with the packages to install as its note:

```bash
cd backend
uv add --no-sync azure-ai-ml azure-identity        # Azure Machine Learning
uv add --no-sync google-cloud-aiplatform           # Vertex AI
uv sync --extra cpu
```

### Credentials

Credentials never go into a pipeline. Store them on the **Secrets** screen, allow the secret for the `deployment`
stage, and set **Credentials** to `secret://NAME`. Any other value is refused when the step is built (and the value is
not echoed in the error). The step reads the secret when it starts; the Deployments screen reads it again for status,
Try it and delete. Every read is recorded in the secret's use log.

| Target | Secret value | Without a secret |
|---|---|---|
| SageMaker | `{"aws_access_key_id": "...", "aws_secret_access_key": "...", "aws_session_token": "..."}` (token optional) | boto3's default chain (environment, `~/.aws`, instance role) |
| Azure ML | `{"tenant_id": "...", "client_id": "...", "client_secret": "..."}` (a service principal) | `DefaultAzureCredential` (`az login`, managed identity) |
| Vertex AI | a service account JSON key file's content | Application Default Credentials |
| HF Endpoints | the access token | refused: a secret is required |

### Settings per target

- **SageMaker:** `image_registry` (e.g. `123456789012.dkr.ecr.eu-west-1.amazonaws.com`), `cloud_region`,
  `sagemaker_role_arn`; instance type default `ml.m5.large`. The push logs in to ECR with the same credentials.
  SageMaker starts the container with `serve` and calls `/ping` and `/invocations` on port 8080, so the image gets a
  small shim as its entry point (`sagemaker.py` `SHIM`) that maps them to `/health` and `/predict` (or the route
  named in the `route=` custom attribute). Each deployment creates a new model and endpoint config; delete removes
  the endpoint only.
- **Azure ML:** `image_registry` (the workspace's ACR, e.g. `acme.azurecr.io`), `azure_subscription_id`,
  `azure_resource_group`, `azure_workspace`; instance type default `Standard_DS3_v2`. The push uses Docker's stored
  login: run `az acr login --name <registry>` on the machine that builds. The endpoint uses key auth; Try it reads
  the key from Azure. Only `/predict` is routed, so Try it turns `/generate` and `/fill-mask` bodies into `/predict`
  bodies.
- **Vertex AI:** `image_registry` (e.g. `europe-west4-docker.pkg.dev/my-project/models`), `gcp_project`,
  `cloud_region`; machine type default `n1-standard-2`. The push logs in with an OAuth token of the same credentials.
  Try it uses `rawPredict`. Delete undeploys and deletes the endpoint; uploaded models stay in the Model Registry.
- **HF Endpoints:** `hf_namespace` (user or organization), `cloud_region` (e.g. `us-east-1`), `hf_vendor`
  (`aws`, `azure`, `gcp`); instance type `<instanceType>:<instanceSize>`, default `intel-spr:x2`. The model is
  uploaded to the private repository `<namespace>/<endpoint name>` and served by Hugging Face's own container
  (`text-generation` or `fill-mask`), so only transformers language models saved by the platform work: Model Studio
  graph models and int8-optimized models are refused with a pointer to a container target.

The endpoint name defaults to `mw-<first 12 hex digits of the deployment id>`; set `cloud_endpoint_name` (lower case
letters, digits and `-`, up to 32 characters) to reuse an endpoint: a new deployment with the same name updates it.
`Require an API key` does not apply to cloud targets (the provider authenticates callers) and is refused there.

### Known limits

- The container targets build with the Docker daemon of the process that runs the step; they do not go through the
  deploy runner (`DEPLOY_RUNNER_URL`), so in the Compose setup they need a worker with Docker (ISS-0198).
- The Deployments list does not call the providers for every row (status `unknown`); the detail view asks the
  provider.
