# D23: Compute nodes, workers and how steps and projects use them

Purpose: define how an admin attaches compute (this machine, other servers, cloud machines, a Kubernetes cluster), how each machine runs one or many isolated workers on separate or shared GPUs, how every step of a pipeline (data, training, deployment, and the engines inside them) is matched to a worker, how projects run in parallel without reading each other's data, and what is built in which order.

Status: in progress (2026-12-21); §0 is the architecture overview and §15 the build plan. Built: the worker package and SSH provisioning panel (#222, ISS-0415), phase 0 (project data isolation, #224) and phase 1 (worker flags, nodes and units, the node agent with the process launcher; #227) and phase 2 (step requirements, the Placer and per-unit streams, the node API and Workers editor, attach flows, reachability check, metering by unit; #230) and phase 3 (fair share between projects, unit reservations, editable default quotas; #232) and phase 4 (the docker runtime and engine environments; #233) and phase 5a, 5b (gang scheduling and multi-node DDP and FSDP; #234) and phase 6 (the PySpark preprocessing engine, local and on a cluster; #236) and phase 7 (the kubernetes launcher, Lambda and RunPod cloud targets; branch `feat/compute-kubernetes-launcher`). DeepSpeed (5c) is a design. It extends [D14](d14-distributed-orchestration.md) (orchestration), [D15](d15-scheduling-and-recovery.md) (scheduling, recovery, cost), [D17](d17-security-and-isolation.md) (isolation) and [D21](d21-screen-api-contracts.md) ("Compute"), and reads [01-audit.md](01-audit.md) for what exists. Difficulty labels follow the [README](README.md).

---

## 0. Architecture at a glance

### 0.1 Components

```
 Browser: Compute page, Builder, Settings
     │  REST + WebSocket (admin routes for compute)
     ▼
┌──────────────────────────── API process (FastAPI, one instance) ─────────────────────────────┐
│ api/routes/compute.py ── nodes, units, registrations, SSH and cloud provisioning, reachability │
│   NodeStore, UnitStore (run-store DB) ── PlanPublisher ──────────▶ Redis compute:plan:{node}   │
│                                                                                              │
│ api/routes/pipeline.py ── project path check (phase 0)                                       │
│ PipelineOrchestrator ── PipelineExecutor (dependency order, pause, retry)                    │
│   ready step ─▶ Requirements (catalog defaults + step overrides)                             │
│              ─▶ QuotaGate (admit / wait / refuse)                                            │
│              ─▶ Placer (fair share, matching, reservations, gang) ◀── capacity from heartbeats│
│              ─▶ Dispatcher ──────────────────────────────▶ Redis stream tasks:unit:{unit}     │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
            │ Redis (private network or VPN)                    │ Artifact store (var/ or S3)
            ▼                                                   ▼
┌─────────────────────── Node (any machine: local, server, SSH, cloud, k8s) ───────────────────┐
│ node agent ── reads its plan, reconciles, restarts, drains, heartbeats (GPUs, unit states)    │
│   Launcher: process | docker | kubernetes                                                     │
│   ├─ unit w0  CUDA_VISIBLE_DEVICES=0,1  pools=gpu         reads tasks:unit:w0                 │
│   ├─ unit w1  CUDA_VISIBLE_DEVICES=2,3  pools=gpu         reads tasks:unit:w1                 │
│   └─ unit w2  no GPU                    pools=cpu,deploy  reads tasks:unit:w2                 │
│ each unit: with_artifacts (fetch inputs, store outputs) ─ metering ─ stage handler            │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 0.2 Key decisions

| Decision | Chosen | Why | Rejected |
|---|---|---|---|
| Who places a step | A central **Placer** in the API assigns each step to one unit and writes it to that unit's stream (`tasks:unit:{id}`) | It knows every unit's GPUs, memory, pools and project reservations from the heartbeats, so GPU count, fair share, reservations and gang scheduling are one decision in one place. Redis consumer groups hand a message to any reader, so filtering on read would mean taking and re-queuing tasks. | One stream per pool (cannot match GPU count or memory); filter on read |
| How a node learns its plan | Pull: the agent reads `compute:plan:{node}` from Redis | No inbound connection after joining; works behind NAT and for cloud machines; the same mirror pattern as run controls (`pipeline:controls`) | Push over SSH (needs inbound access to every node) |
| Isolation unit | One unit = one OS process (or container, or pod) | Separate memory and CUDA context; a crash stays in its unit | Threads in one worker |
| Default runtime | `process`, with `auto` choosing Docker or Kubernetes when asked for and available | No extra infrastructure to start | Docker by default (needs the NVIDIA container toolkit everywhere) |
| Ray | Stays a platform-wide backend | It places steps itself; mixing two placers is unsafe | Ray as a per-node runtime |
| Data between machines | Artifact store required when any node besides the local one exists | The `with_artifacts` hook already fetches inputs and stores outputs | Shared filesystem assumed |
| Old workers | A worker started without an agent reads the shared stream as today; the Placer sends a step there only when no agent-managed unit is configured | Existing setups keep working | A breaking switch |

### 0.3 Life of a step

1. **Submit:** `POST /pipelines/execute`. The route refuses inputs outside the project (phase 0) and model graphs of other projects.
2. **Ready:** the executor finds a step whose upstream steps are done and works out its requirements: GPUs, memory, nodes, pool, environment.
3. **Quota:** `QuotaGate.admit` returns admit, wait (with the reason), or refuse.
4. **Placement:** the Placer lists units that are online, not draining, have the pool and environment, enough free GPUs and memory, and are reserved for this project or unreserved. Waiting steps are ordered by fair share, then priority, then age. It picks the best fit (the unit that leaves the fewest GPUs idle). A multi-node step waits until K units on K nodes are free and takes them together. A step no configured unit could ever take is refused with the reason. A step that waits says so in its run log ("Not started yet: waiting for a unit (...)", repeated every 30 s, then "Placed after Ns"), its status is `queued` meanwhile, and when the units it waits for are in the plan but no node agent runs them, the reason says to start the agent (the `node-agent` compose service, profile `agent`).
5. **Dispatch:** the task goes to `tasks:unit:{id}`; the assignment is recorded, and the queue shows it.
6. **Run:** the unit takes it, `with_artifacts` fetches missing inputs, metering records `placement` (now with `unit_id`), the handler runs, outputs go to the store, and the result is signed when registration is required.
7. **Finish:** the executor marks the step, releases the quota claim and the unit, and moves on.
8. **Failure:** if the unit dies, its lease expires; the Placer re-places the step (crash resume picks up the latest checkpoint) and the agent restarts the unit.

### 0.4 Attaching a node

1. The admin chooses the kind in **Add compute** (this machine, another server, SSH, cloud, Kubernetes).
2. The API creates a node and a one-time join token.
3. The agent gets onto the machine: started by the API (this machine), run by the admin from the dialog's install and join commands (another server), started over SSH (SSH and cloud), or as pods (Kubernetes).
4. The agent's first heartbeat redeems the token and reports the GPUs; the reachability check reports Redis, API and artifact store.
5. The admin edits the Workers plan (or keeps auto: one unit per GPU); the API publishes it; the agent starts the units.
6. The units heartbeat and appear on the Compute page; the Placer can use them.


## 1. What was asked

This document comes from a design discussion. The asks, in the order they came up:

1. Register GPUs in the UI: two free GPUs on this machine and two on other machines.
2. Attach a machine without downloading the whole code base (an installable package).
3. A form on the Compute page to provision a GPU machine over SSH, with a list of the machines it started and a way to stop them.
4. Run one or several workers on a powerful machine, on separate or shared GPUs, isolated so one worker's failure does not touch the others.
5. Let the admin choose how workers run (process, Docker, Kubernetes, Ray) or leave it on auto.
6. Attach local servers and cloud compute.
7. Run several kinds of job at once: data pipelines, model pipelines, deployments.
8. Let users pick different engines for a step (pandas or PySpark; PyTorch, PyTorch distributed or DeepSpeed) and run them.
9. Let two users in different projects run different pipelines in parallel, with their data and runs separate.
10. Make sure the steps of one pipeline can actually use the compute.
11. A clear unit of compute to schedule, limit and bill.

## 2. Requirements

Priorities: **M** must, **S** should, **C** could. Section numbers say where a requirement is met.

### 2.1 Attaching compute

| ID | Requirement | Pri | § |
|---|---|---|---|
| A1 | An admin attaches compute from the Compute page, never by editing files. | M | 6, 12 |
| A2 | The platform's own machine can be attached as compute. | M | 6.1 |
| A3 | Another server can join with a one-time command and no repository checkout (installable package). | M | 6.2 |
| A4 | The platform can start workers on a machine over SSH, from a form, and stop them from the list. | M | 6.3 |
| A5 | Cloud machines join the same way; provider APIs (Lambda, RunPod) create and delete instances. | S | 6.4 |
| A6 | A Kubernetes cluster can run workers as pods. | C | 7.3 |
| A7 | A reachability check tells the admin, before any step runs, whether a new machine can reach Redis and the artifact store. | S | 6.5 |
| A8 | Anything the platform cannot use is shown as "not set up" with the missing setting, never hidden. | M | 6, 12 |

### 2.2 Workers and compute units

| ID | Requirement | Pri | § |
|---|---|---|---|
| W1 | A machine runs one or several workers; the admin edits the list in the UI. | M | 4, 5 |
| W2 | Each worker is given separate (dedicated) GPUs, or shares GPUs with others when the admin allows it. | M | 4.3 |
| W3 | A shared GPU can carry a per-worker memory cap. | S | 4.3 |
| W4 | Workers are isolated: one worker's crash, hang or out-of-memory does not stop another worker (dedicated GPUs: full; shared GPUs: documented limit). | M | 9 |
| W5 | A dead worker restarts with backoff and a crash-loop limit; the step it held is queued again. | M | 9 |
| W6 | Plan changes apply live; removing a worker lets its current step finish (drain), with "stop now" as an option. | M | 5.3 |
| W7 | The admin chooses the runtime (process, Docker, Kubernetes) per node, or auto; auto shows what it chose and why. | M | 7 |
| W8 | Auto layout needs no configuration: one worker per GPU, plus CPU workers; it never overlaps GPUs by itself. | M | 7.4 |
| W9 | Ray stays a platform-wide choice that needs a restart. | M | 7.5 |

### 2.3 Steps and scheduling

| ID | Requirement | Pri | § |
|---|---|---|---|
| S1 | Each step declares what it needs (GPUs, memory, node count, pool, engine environment); defaults come from the stage catalog. | M | 8.1 |
| S2 | A step runs only on a worker that matches (pool, enough GPUs, enough memory). | M | 8.2 |
| S3 | A step no worker could ever satisfy fails at submit time with the reason; other waiting steps show why they wait. | M | 8.3 |
| S4 | Data, training and deployment steps run side by side without a long CPU step holding a GPU worker (pools); idle GPU workers may take CPU work by an admin switch. | M | 8.2 |
| S5 | Multi-node distributed jobs are gang scheduled: all nodes or none. | S | 8.4 |
| S6 | Steps on different machines hand data over through the artifact store. | M | 8.5 |
| S7 | The run view shows which unit ran each step. | S | 11 |

### 2.4 Engines

| ID | Requirement | Pri | § |
|---|---|---|---|
| E1 | A step can choose its engine from a backend-driven list (preprocessing: pandas, PySpark; training: none, DDP, FSDP, DeepSpeed). Unbuilt choices show as "coming soon". | M | 10 |
| E2 | Engines with conflicting dependencies run in their own environments. | S | 10.3 |
| E3 | Single-node DDP and FSDP are placed only on a worker with enough GPUs. | M | 10.2 |
| E4 | PySpark runs in local mode first, then against a cluster. | C | 10.1 |

### 2.5 Projects

| ID | Requirement | Pri | § |
|---|---|---|---|
| P1 | Projects run in parallel on shared compute. | M | 8.6 |
| P2 | One project cannot starve another: fair sharing between projects. | M | 8.6 |
| P3 | Admin-set default quotas, and compute that can be reserved for a project. | S | 8.6 |
| P4 | A project cannot read another project's files, runs, secrets or platform files through a stage input. | M | 9.2 |
| P5 | Quota and admission state survives more than one API process. | C | 8.6 |

### 2.6 Cost, audit, operations

| ID | Requirement | Pri | § |
|---|---|---|---|
| C1 | Cost per step is metered per compute unit, with a stated rule for shared GPUs. | S | 11 |
| C2 | Plan edits, provisioning and worker control are audited and admin-only. | M | 13 |
| C3 | The node view shows each worker's state, step, GPUs, restarts and last error, with restart, drain and stop. | M | 12 |

## 3. Starting point (what exists)

Verified by reading the code on 2026-12-21.

| Exists | Where | Notes |
|---|---|---|
| Shared workers on a Redis stream; any free worker takes the next task | `core/pipeline/engine/orchestration/` (`pipeline_bridge.py:227` `dispatch`, `worker.py`) | Tasks carry tags `node_type:…`, `execution:…`; no worker reads the tags. A worker takes one task at a time (`capacity=1`). |
| Worker id and machine id both default to the hostname | `runner.py:63,73`, `worker.py:57` | `--worker-id` exists; no `--machine-id`, no GPU flag. |
| Machines grouped by `machine_id` | `core/pipeline/compute/service.py:151` | Several workers on one host already show as one machine. |
| One join token can be redeemed again by the same machine id | `registration_store.py:110-135` | One token can serve every worker on a host. Expiry is checked only on the first redeem, so later workers on the same host can use it after the hour. A second host is refused. |
| Metering records machine, worker and visible GPUs, and respects `CUDA_VISIBLE_DEVICES` | `compute/metering.py` | Cost is wall-clock time times visible GPUs. |
| Step admission by memory reservation and project quota | `scheduler.py` (`DEFAULT_MEMORY_GB`, `node_requirements`), `quotas.py` | Quotas: concurrent steps, memory, GPU-hours, budget. Preemption only inside one project. No fair share. |
| Node `resources` is a free dict (default `{cpu: 1, memory: "2Gi"}`) | `core/engines/runs/models.py:15`, `scheduler.node_requirements` | Shared-memory and local admission read only `cpu` and `memory_gb`; a `gpu` key is ignored there. The Ray backend already asks Ray for `gpu` (`ray_backend.task_resources`). No pool or target anywhere. |
| SSH provisioning (backend) | `compute/cloud/ssh_gpu.py`, `api/routes/compute.py:217-260` | Lambda and RunPod: phase 7b, since D27 step 3 in `plugins/modelwright-cloud`. |
| Registration (join token, command) | `compute/registration.py` | `ORCHESTRATION_BACKEND=shared_memory` is required. |
| Ray backend | `plugins/modelwright-distributed` (`compute/ray_backend.py` before D27) | A different orchestration backend: each step is a Ray task asking for the step's CPUs, GPUs (`resources.gpu`) and memory, so Ray already places GPU steps. Needs the `ray` package and a cluster. |
| DDP, FSDP and DeepSpeed ZeRO-1/2 training (the vision-language trainer also takes FSDP and DeepSpeed), multi-process on one node | `engines/ml/training/distributed.py`, `options.py` | Multi-node: the same step is started on each machine by hand (proved on a kind cluster, CPU and gloo). No PySpark. |
| Docker model servers through the deploy runner | `engines/ml/serving/deploy.py`, `core/features/deployment/runner.py` | Containers labelled `llm-platform.deployment`. |
| Project scoping of runs, graphs, datasets, jobs, WebSockets, deployments | `api/project_scope.py`, `api/routes/pipeline.py:63-139`, `tests/security/test_projects.py` | |
| Worker package setting and install command (uncommitted) | `COMPUTE_WORKER_PACKAGE`, `registration.install_command` | A wheel built with `uv build --wheel` is 4.5 MB and installs the whole backend with its dependencies. |
| "Provision over SSH" panel (uncommitted) | `frontend/src/pages/Compute/CloudMachines.jsx` | Not exercised against a real machine. |

Gaps found while reading, each of which a requirement above closes:

- No compute target on a step, no matching, no pools in the shared-memory path (S1 to S4). Ray places by GPU count but has no pools or project fairness.
- `ORCHESTRATION_BACKEND` and the SSH settings are shown on the Settings screen but cannot be edited there (`runtime_settings.py`: only `PIPELINE_WORKERS`, `MAX_UPLOAD_MB`, `SCRAPER_MAX_REQUESTS_PER_SECOND` are editable).
- Project isolation gaps, §9.2.

## 4. Concepts

```
Node ── a machine that can run workers (local, remote, SSH, cloud, Kubernetes)
 └─ Worker plan ── the list of compute units on that node
     └─ Compute unit ── one worker's slice: GPUs, CPU, memory, pools, runtime, rate
```

### 4.1 Node

| Field | Meaning |
|---|---|
| `id`, `name` | Identity; `id` is the machine id the workers report |
| `kind` | `local`, `registered`, `ssh`, `cloud`, `kubernetes` |
| `host`, `user` | For `ssh` and `cloud` |
| `provider` | Cloud target id when `kind=cloud` |
| `runtime` | `auto`, `process`, `docker`, `kubernetes`, and the value `auto` resolved to |
| `allow_gpu_sharing` | Whether units on this node may overlap on a GPU |
| `status` | `online`, `lost`, `draining` |
| `gpus` | Detected devices (index, model, memory), read from the machine |

### 4.2 Compute unit

| Field | Meaning |
|---|---|
| `id`, `name` | For example `lab-box-1/w0` |
| `node_id` | The node it sits on |
| `gpus` | GPU indices it may use; empty is a CPU unit |
| `gpu_memory_fraction` | 0 < f ≤ 1, used when the GPUs are shared |
| `cpu_cores`, `memory_gb` | Optional limits; enforced by the Docker and Kubernetes runtimes, advisory for `process` |
| `pools` | Job classes it accepts: `gpu`, `cpu`, `deploy` |
| `runtime` | Inherited from the node unless overridden |
| `rate` | Price per hour (§11) |
| `desired` | `running` or `stopped` |

One unit is one worker: one OS process, container or pod. This is the isolation boundary (§9).

### 4.3 GPU assignment modes

| Mode | Rule | Isolation |
|---|---|---|
| Dedicated | Units' GPU sets are disjoint | Full: each unit has its own CUDA context and GPU memory |
| Shared | The node has `allow_gpu_sharing`; units list the same GPU, each with a memory fraction; fractions on one GPU sum to ≤ 1 | Weaker: GPU memory is shared, so one unit's out-of-memory can hit another; the fraction cap (torch per-process memory fraction) reduces this |
| CPU only | `gpus` empty | Full |

Validation (API and UI): overlapping GPUs without `allow_gpu_sharing` are refused; fractions summing over 1 are refused; a GPU index the node does not have is refused. MIG and fractional-GPU hardware are out of scope.

## 5. Architecture

### 5.1 The node agent

A small supervisor runs on every node (`python -m backend.core.pipeline.engine.orchestration.runner node-agent`, code in `core/pipeline/compute/agent/`). It owns the node's units:

1. Reads the node's plan and reconciles: starts missing units, stops removed ones, restarts dead ones.
2. Starts each worker through a **launcher** for the node's runtime (§7).
3. Sets each worker's environment before any import of torch: `CUDA_VISIBLE_DEVICES`, the worker id (`<node>/<unit>`), the machine id, the memory fraction, and the pools it accepts.
4. Restarts a dead worker with exponential backoff (2 s, doubling, at most 60 s); after 5 crashes in 10 minutes it marks the unit `crash_loop` and stops restarting it until the unit's settings change (W5).
5. Reports unit status in its heartbeat (`compute:agent:{node_id}`, expires after 60 s) and acknowledges the plan version it applied (`compute:plan-applied:{node_id}`).

Each worker runs in its own session, so a restart of the API, of the agent or of the agent's parent does not kill running workers. The agent records each worker (`var/agent/<unit>.json`: pid and unit) and a restarted agent adopts the workers still running, checking the process's command line so a reused pid is not taken for a worker. The admin may also run the agent under systemd. Until a plan is published (phase 2), the agent runs one worker with every GPU (as `pipeline-worker` alone does) or, with `--layout auto`, the auto layout; a plan that disappears after one was read (the node was removed) drains every unit.

Worker changes in `runner.py`: `--gpus`, `--machine-id`, `--pools`, and a default worker id that is unique on the host. These can be used without the agent for a single worker.

### 5.2 Plan store and delivery

- The API stores nodes and units in the run-store database (new tables, an Alembic revision). The UI and API are the only writers.
- The API mirrors each node's plan to a Redis key (`compute:plan:{node_id}`) with a version number. The agent watches it, applies the plan, and writes back the version it applied. This follows how run controls are already mirrored to Redis.
- Pull, not push: after the first attach, no inbound connection to the node is needed. This is what lets cloud machines and machines behind NAT work.

### 5.3 Applying changes

| Change | Behaviour |
|---|---|
| Add unit | Started at once |
| Remove or stop unit | `draining`: takes no new tasks, finishes its step, then stops; "stop now" kills it and the step is queued again |
| Change GPUs or limits | Treated as remove then add, after drain |
| Node removed | All units drain; the registration is revoked (existing behaviour) |

## 6. Attaching compute

All kinds converge on: a worker on the machine joins the Redis queue under a one-time registration, and the node agent runs the plan.

### 6.1 This machine (A2)
"Add local compute": the API starts the agent on its own host with the chosen plan. It needs `ORCHESTRATION_BACKEND=shared_memory` and Redis. The agent runs in its own session (§5.1). With `local`, steps still run in the API's pool and nothing changes.

### 6.2 Another server (A3)
Register Machine…: a one-time join token plus, when `COMPUTE_WORKER_PACKAGE` is set, an install command (venv and `pip install <package>`), then the join command, which now starts the agent. The package is the backend wheel. Built (ISS-0415): the setting, the `install_command` field and the two-step dialog; the wheel is published with each version tag (`publish.yml`, job `wheel`), and the `ssh` cloud target installs it before starting the agent (§14, open question 3).

### 6.3 SSH (A4)
Provision over SSH: the platform logs in with `COMPUTE_CLOUD_SSH_KEY_PATH` and starts the agent with the join command. Built: the backend and the form. Changes: the free-text GPU count is replaced by the unit plan; "Stop" stops the agent's process group, not one pid. The host must be in the API host's `known_hosts` (the client rejects unknown host keys).

### 6.4 Cloud providers (A5)
A `CloudComputeTarget` per provider creates an instance through the provider's API, then runs the SSH bootstrap, and deletes the instance on stop. Registered in `cloud/registry.py`; until built, listed in `PLANNED_TARGETS` ("coming soon"). Each needs a real account to prove it; tests use a fake client. A rented VM with SSH already works through §6.3.

### 6.5 Reachability and data (A7)
- **Redis:** a cloud node cannot reach a private Redis. Recommended: a VPN (WireGuard or Tailscale) so every node sees the API host and Redis on a private address; avoid exposing Redis publicly.
- **Data:** nodes without the shared `var/` need `ARTIFACT_STORE=s3`; without it a step on another machine cannot find its inputs.
- **Check:** `POST /compute/machines/reachability` (run from the new node by the agent at start, or by the admin through SSH) tests Redis, the API, and a write and read on the artifact store, and the dialog shows each result. Egress cost for large datasets is shown as a note.
- **Trust:** join tokens are single use and expire in 60 minutes; `COMPUTE_REQUIRE_REGISTRATION` refuses results from unregistered machines.

### 6.6 Add compute dialog (A1)
Step 1 where (this machine, another server, SSH, cloud provider, Kubernetes); step 2 what it has (detected GPUs, name, price); step 3 how it runs (runtime, then the Workers editor). Defaults to Auto everywhere.

## 7. Runtimes

### 7.1 Launcher interface
```
class Launcher(Protocol):
    id: ClassVar[str]
    def availability(self) -> Availability          # for "not set up" with a reason
    def start(self, unit: ComputeUnit, command: list[str], env: dict[str, str]) -> Handle
    def stop(self, handle: Handle, graceful: bool) -> None   # graceful: drain (SIGTERM to the worker); else kill its group
    def status(self, handle: Handle) -> int | None           # None while running, else the exit code
    def adopt_all(self, node_id: str) -> list[tuple[Handle, ComputeUnit]]   # workers a previous agent left running
    def forget(self, handle: Handle) -> None
```
The agent builds the worker's command and environment (`agent.worker_command`, `worker_env`); a launcher only runs them. `launchers.launcher_for(runtime)` gives the launcher of a runtime. Since phase 4 the agent holds the `process` and `docker` launchers, resolves each plan's runtime (§7.4) once per plan version, lets a unit name its own runtime, and remembers which launcher started each worker (a runtime change drains the worker, then starts it in the new one).
Registered like the deployment and cloud targets; unbuilt ones show as "coming soon".

### 7.2 Runtimes
| Runtime | Start | Limits and isolation |
|---|---|---|
| `process` | subprocess in its own process group | GPU pinning; separate memory space and CUDA context; CPU and RAM limits advisory |
| `docker` | one container per unit with `--gpus device=…`, CPU and memory limits, the worker package image | Hard limits, separate filesystem; needs Docker and the NVIDIA container toolkit |
| `kubernetes` | one pod (or Job) per unit with `nvidia.com/gpu` requests | Cluster scheduling and limits; needs a cluster and a GPU device plugin |

### 7.3 Kubernetes
Only a launcher, not a second scheduler: pods run the same worker and join the same Redis queue. Built in phase 7a (§15.6 notes); checked on a real kind cluster.

### 7.4 Auto
Resolves, per node, and records both the choice and the resolved value (so changing auto later does not move running workers):

1. Node belongs to a configured Kubernetes cluster: `kubernetes`.
2. The plan asks for shared GPUs with caps, or strict isolation, and Docker with the NVIDIA toolkit is available: `docker`.
3. Otherwise `process`.

Auto layout: one dedicated worker per GPU; a CPU-only node gets one CPU worker; plus a CPU worker per few cores if the admin enabled CPU pools; a deploy-pool worker where Docker is available. Auto never overlaps GPUs.

### 7.5 Ray
Ray dispatches steps itself (each step a Ray task with its CPUs, GPUs and memory), so it cannot be mixed per node with queue-pulling workers. It already gives GPU placement per step; it does not give pools, project fair share or the plan UI. It stays `ORCHESTRATION_BACKEND=ray`, platform-wide. `ORCHESTRATION_BACKEND` becomes editable in Settings with a "restart required" notice (using the existing `requires_restart` flag); auto never switches it, since changing the queue under live runs is not safe.

## 8. Scheduling and routing

### 8.1 Step requirements (S1)
A node's `resources` grows from `{cpu, memory}` to:

| Field | Default source |
|---|---|
| `gpus` | Stage catalog by type (training and fine-tuning: from the model size estimate or 1; preprocessing: 0) |
| `memory_gb` | Existing estimate (`node_requirements`) |
| `nodes` | 1; more only for multi-node distributed training |
| `pool` | From the job type: `gpu`, `cpu` or `deploy` |
| `engine` | The stage's engine option (§10) |
| `environment` | From the engine (§10.3) |
| `prefer_node`, `require_node` | Optional, advanced |

Values come from the backend stage catalog (`GET /pipelines/stages`); the builder shows them as advanced fields and never hardcodes them.

### 8.2 Pools and matching (S2, S4)
| Pool | Job types |
|---|---|
| `gpu` | training, fine-tuning, evaluation, optimization, batch inference, model graph training |
| `cpu` | data collection, data processing, tokenization, featurize, data pipelines, dataset import, labeling |
| `deploy` | model deployment |

The Placer (§0.2) matches each step to one unit that has the pool, enough free GPUs and enough memory, and writes it to that unit's stream. Today all tasks go to one stream (`shared-memory:tasks`, consumer group `shared-memory-workers`) read with `XREADGROUP`, which hands a message to any reader; per-unit streams keep that mechanism and its lease recovery (`XAUTOCLAIM`) per unit. A `gpu` unit accepts `cpu` tasks only when no `gpu` task waits and the node's "idle GPU takes CPU jobs" switch is on (default on). Within a unit, GPU tasks go first.

### 8.3 Impossible and waiting steps (S3)
At submit time, if no unit in the system could satisfy a step (needs 4 GPUs, the largest unit has 2; needs a pool no unit has), the step fails with that reason. Otherwise the queue shows the cause: no free unit, no memory, quota, waiting for gang.

### 8.4 Gang scheduling (S5)
A step with `nodes = K` reserves one unit on each of K nodes before any rank starts, or none. Then it starts the same step on all K with `node_rank`, a shared `master_addr` and `master_port`, and output on the artifact store. If one rank fails, the job fails as a unit and is queued again as a unit. Aging prevents a large job waiting forever behind small ones. This is the largest piece (substantial engineering).

### 8.5 Data handoff (S6)
The artifact store hook already wraps every handler (`core/platform/storage/step_artifacts.py`: `with_artifacts`, `materialize_inputs` downloads inputs missing on this machine, `upload_outputs` stores outputs); the next step fetches its inputs on whichever unit it runs on. A node set with more than the local machine requires `ARTIFACT_STORE=s3` (checked, §6.5).

### 8.6 Projects in parallel (P1 to P3, P5)
- **Parallelism:** each run is its own execution; steps are admitted individually against memory, GPU needs and quota; all projects compete for the same units.
- **Fair share (P2):** waiting steps are ranked by each project's recent usage (GPU-hours in a sliding window, default 24 h), then by priority, then by age. A project that has used less goes first.
- **Defaults and reservations (P3):** default quotas set in Settings (not unlimited by default); an admin can dedicate units to a project (a unit with `project_ids`), so that project is guaranteed capacity and others cannot use it.
- **Preemption:** same project only. With `COMPUTE_PREEMPTION`, a step waiting for a unit has the Placer pick a running step of its project with a less urgent priority on a unit it fits (`Placer.victim`: least urgent, then newest; never for a multi-node step), and the dispatcher asks it once to give up the unit (ISS-0450). The preempted step is asked to checkpoint and end (pause-to-checkpoint, below), and its unit then goes to the waiting step.
- **Pause-to-checkpoint (ISS-0450):** a preempted step whose job can resume (`resume_from`: training) is not killed. The executor sets its stop control, which the trainers already answer by saving a checkpoint and ending (D13 release pause, with the stop signal standing in for `PREEMPT`), and gives it `COMPUTE_PREEMPTION_GRACE_SECONDS` (default 120, D15 §3 item 7) before it cancels the task. Either way the step is queued again, from its latest checkpoint when one exists, and the attempt is recorded in `metadata["preemptions"]` (`resume_from`, `cancelled`). A step that cannot resume is cancelled at once; a step that failed after the stop is not retried; a user's stop during the grace is final.
- **Multiple API processes (P5):** the quota claims and active executions are in process memory today. Before running more than one API instance, move claims into Redis or the database; until then document "one API instance".

## 9. Isolation and failure

### 9.1 Worker isolation (W4, W5)
| Failure | Effect |
|---|---|
| Worker process crashes or is killed | Only its step fails; the agent restarts the worker; the step is queued again by lease recovery (`claim_stale_tasks`) and crash resume (`COMPUTE_CRASH_RESUME_MAX_ATTEMPTS`), resuming from its latest checkpoint |
| Out-of-memory on a dedicated GPU | Same; other units unaffected |
| Out-of-memory on a shared GPU | May affect units on that GPU; the memory fraction cap reduces but does not remove this |
| Hung worker | Lease expires; the task is reclaimed; the agent kills the unit after a liveness timeout |
| Agent dies | Workers keep running (own session) but are no longer restarted or reconciled; systemd restarts the agent, or for `local` and `ssh` nodes the API restarts it (locally, or over SSH) when the agent's heartbeat stops; a `registered` node without systemd shows `agent lost` until the admin restarts it |
| Node lost | Heartbeats stop; steps are reclaimed; the node shows `lost` |

Process isolation does not separate the filesystem or the OS user. Hard isolation (CPU and RAM limits, separate filesystem) needs the Docker or Kubernetes runtime.

### 9.2 Project data isolation (P4)
Verified 2026-12-21 by reading the code and calling the real checks:

| # | Finding |
|---|---|
| 1 | The per-project path check (`api/routes/pipeline.py` `_literal_paths`) screens only config keys that end in `_path`. A training node with `resume_from`, `dataset`, `input` and `data_dir` set had only `model_path` and `train_data_path` screened. `resume_from` is a real path input (`artifact_resolver.PATH_ONLY_FIELDS`). |
| 2 | `check_input_path` allows any path under `RUNTIME_PATH`: `runs.db` (every project's run records), `config/settings.json`, `logs/app.log`, `data`, `models`, `temp` and `keys/secrets.key` (the key that seals project secrets) were all accepted. Its content was not read. Whether a stage can leak a file depends on how it parses it; not tried. |
| 3 | Ownership covers uploaded datasets and outputs recorded for a run (`orchestrator.path_projects`). The other folders under `var/data` have no per-project folder; unrecorded data (scraped data, files left after a deleted run) is open to any project that guesses the path. |
| 4 | Workers run as the same OS user and share the S3 credentials. |

Phase 0 (built on branch `fix/project-input-isolation`): changes 1 to 4 below. Change 1 is a deny list inside the runtime folder (platform files and `temp/`) instead of a list of allowed folders, so existing inputs keep working. Change 3 is checked when each step starts (`resolve_job_inputs`), which covers every route; older outputs without a project folder rely on the run registry at submit. Remaining gaps are listed in ISS-0416.

Phase 0c (branch `fix/project-check-remaining-readers`): the readers of literal paths outside the stage steps run the same project check (`artifact_resolver.check_input_project`) after `check_input_path`: data pipeline sources (`data_pipelines/context.py`), evaluation report thumbnails (`evaluation/reports.py`), labeling suggestion models (against the project of the task's dataset, `labeling/suggestions.py`) and Model Studio inspection checkpoints (`model_studio_controller._prepare_inspection`). Deployments keep their build contexts, Kubernetes manifests and token files in `var/data/deployments/<project>/` (`deployment/deployer.deployment_root`); the API sends the project of its build-context root to the deploy runner (`project_id` on `/deploy`, `/kubernetes`, `/candidates` and `/upgrade`, default `default`), and token files of deployments made before this layout are still read from the flat `var/data/deployments/`. What is left of §9.2 is finding 4 (shared OS user and S3 credentials).

Required changes:
1. Narrow the allowed input roots from all of `var/` to the data folders (`data`, which holds `uploads`, and `models`, `mlruns`); exclude `runs.db`, `config`, `keys`, `logs`, `temp`, `bundles`, `plugins`. The keys folder is the most urgent.
2. Screen every path input using the resolver's field lists (`INPUT_FIELDS`, `PATH_ONLY_FIELDS`), not only `*_path` keys.
3. Write each project's outputs under a project folder (`var/data/<project>/…`) so "is this under my project's folder?" is the check, not a registry.
4. Tests with two projects: `resume_from`, `runs.db`, the keys folder, another project's output.
5. Record the narrower rules in `ISSUES.md` (ISS-0046 notes the literal-path case only).

## 10. Engines

### 10.1 Preprocessing: pandas and PySpark
- **pandas:** a normal `cpu`-pool step (today's behaviour; pandas is a dependency).
- **PySpark local:** a Spark session inside the worker with a memory and core reservation; runs on one machine.
- **PySpark cluster:** the worker submits to a configured Spark cluster (standalone, YARN, Kubernetes) and waits, reporting progress. Needs a cluster and admin settings.
- Built in phase 6 (§15.6): the preprocessing step's `engine` setting (`pandas` | `pyspark`); see the phase 6 notes. The Featurize stage takes the same `engine` setting for the `image_text` data type (D24 phase 6b, ISS-0545), in the same `spark` environment.

### 10.2 Training: PyTorch, DDP, FSDP, DeepSpeed
- **Single GPU:** a normal `gpu` step.
- **DDP and FSDP, one node:** built (`distributed.py`); the step asks for N GPUs and is placed only on a unit with ≥ N (E3). The worker spawns the ranks.
- **DeepSpeed:** a new `distributed_strategy` value with its own launcher and config; not built.
- **Multi-node:** needs gang scheduling (§8.4).

### 10.3 Environments (E2)
PySpark and DeepSpeed bring dependencies that conflict with the base worker environment. Each engine declares an environment (a pip extra, a container image, or a venv). The `process` runtime uses a venv per environment on the node; the `docker` and `kubernetes` runtimes use an image. A unit lists the environments it provides; the step's `environment` must match.

## 11. Metering and cost (C1, S7)

- `placement` on each step gains `unit_id` (and keeps machine, worker, visible GPUs); the run view shows it.
- Cost per step = unit-hours × the unit's rate. A unit's rate defaults to the node's GPU-hour rate × its GPU count.
- **Shared GPU rule (proposed, needs your decision):** split the GPU's rate by memory fraction.
- Old runs keep their recorded machine and GPUs and show "unit not recorded".
- `costs.py` keeps reading old rows.

## 12. API and UI

### 12.1 Endpoints (admin only; contracts first in `api/planned/` per D21, then moved to `api/schemas/`)
| Endpoint | Purpose |
|---|---|
| `GET /compute/nodes`, `POST /compute/nodes` | List and add nodes (local, registered, ssh, cloud, kubernetes) |
| `GET/PATCH/DELETE /compute/nodes/{id}` | Read, change runtime or sharing, remove |
| `GET/PUT /compute/nodes/{id}/units` | The plan; validated (§4.3); returns the resolved auto choice and why |
| `POST /compute/nodes/{id}/units/{unit}/{restart\|drain\|stop}` | Worker control |
| `POST /compute/machines/reachability` | Reachability check (§6.5) |
| `GET /compute/runtimes` | Launchers and whether each is available |
| `GET /compute/queue` | Existing; adds pool and the reason a step waits |
| Existing | `/compute/machines/registrations`, `/compute/cloud/targets`, `/compute/cloud/machines` (kept) |

Every new route falls under a prefix `auth.action_for` maps to an admin action.

### 12.2 Settings (Settings screen catalog)
`ORCHESTRATION_BACKEND` (editable, restart required), default node runtime, `COMPUTE_WORKER_PACKAGE` (built), SSH key and user (built, read-only), Kubernetes context, default project quotas, fair-share window, "idle GPU takes CPU jobs" default.

### 12.3 Compute page
- **Add compute** dialog (§6.6).
- **Nodes:** each node with its runtime (and the resolved auto value with the reason), status, GPUs; open it for the **Workers editor**: units table with name, GPUs (pick from the node's GPUs), memory fraction, limits, pools ("Handles"); validation before save; live apply.
- Per worker: status, current step, restarts, last error; Restart, Drain, Stop. Each machine's own page
  ([D28](d28-machine-detail.md)) has the full list, with its live steps, stale workers and step history.
- **Provisioned over SSH** panel (built) lists the machines the platform started.
- **Queue** shows pool and the waiting reason.

## 13. Security

- Admin-only routes; plan edits, provisioning and worker control are audited (`annotate`).
- Secrets (SSH key path, cloud keys, S3 keys, Redis password) are reported as set or not set and are never shown; the join command masks the Redis password.
- SSH uses `RejectPolicy` (unknown host keys are refused).
- Join tokens: single use, 60 minutes, hashed in the database; `COMPUTE_REQUIRE_REGISTRATION` refuses results from unregistered machines.
- The agent runs workers as its own user; the Docker runtime mounts only the artifact store and the unit's scratch directory.
- Redis is never exposed publicly; the reachability check warns when the configured address is public.
- Project isolation: §9.2.

## 14. Open questions

1. ~~**Shared-GPU billing:** split by memory fraction or bill the full GPU.~~ Decided (phase 2): a unit's GPU-hours are multiplied by its memory fraction (`MW_GPU_MEMORY_FRACTION`); a unit with its own rate is billed unit-hours × rate.
2. **Local attach:** agent in its own session started by the API (proposed), or systemd only?
3. ~~**Worker package size:** how slim must a worker-only package be?~~ Decided (ISS-0415): no worker-only extra. A worker runs any stage, training included, so it needs the backend's runtime dependencies anyway; the wheel is the package (`backend[cu]` for GPUs). The publish workflow attaches it to each version tag's GitHub release, and SSH and Lambda provisioning install it before the agent joins when `COMPUTE_WORKER_PACKAGE` is set. Since 2027-01-01 `modelwright-worker/` wraps it: a thin wheel that pins the backend of its version and adds the `mw-worker` command (`init`, `tunnel`, `start`, `status`, `stop`); the release carries both wheels.
4. **Shared-GPU limits:** is the memory fraction cap enough, or are hard limits (MIG, containers) required?
5. ~~**Pool routing:** one stream per pool or filter on read.~~ Decided: a central Placer and one stream per unit (§0.2), after reading `shared_memory.py`.
6. ~~**Idle GPU workers taking CPU jobs.**~~ Decided: on by default, `COMPUTE_IDLE_GPU_TAKES_CPU` on the Settings screen; a step that names its pool (`compute_pool`) never moves, and an idle GPU unit takes no CPU step while a GPU step waits.

## 15. Build plan

**One pull request per phase.** The lettered parts of a phase (0a, 0b, 1a, ...) are commits in that phase's pull request, not pull requests of their own. Each phase's pull request ends with: tests green, the ruff, mypy and ESLint ratchets clean, module READMEs regenerated (`scripts/module_readmes.py`), and `ISSUES.md`, `TODO.md`, D21 and `01-audit.md` updated. New routes start as contracts in `api/planned/` (D21) and move to `api/schemas/` when built. Sizes: **S** a few files, **M** one area, **L** several areas.

### 15.1 Order and dependencies

```
Phase 0  isolation fixes ─────────────────────────────────────────────── (independent, first)
Phase 1  1a worker flags ─▶ 1b nodes and units ─▶ 1c node agent
Phase 2  2a step requirements ─┐
         1b,1c ────────────────┴▶ 2b Placer and unit streams ─▶ 2c API ─▶ 2d UI ─▶ 2e attach flows
                                                               └▶ 2f metering and cost
Phase 3  2b ─▶ 3a fair share, default quotas, reservations ─▶ 3b two-project concurrency test
Phase 4  1c ─▶ 4a docker launcher ─▶ 4b engine environments
Phase 5  2b ─▶ 5a gang scheduling ─▶ 5b multi-node training ─▶ 5c DeepSpeed (needs 4b)
Phase 6  4b ─▶ 6a PySpark local ─▶ 6b PySpark cluster
Phase 7  1c ─▶ 7a kubernetes launcher;  2e ─▶ 7b cloud provider targets
```

Milestone **M1 (after 2e):** the original scenario works from the UI: this machine's two free GPUs and another machine's two GPUs attached, one unit per GPU, and a pipeline whose preprocessing runs on a CPU unit and whose training runs on a GPU unit, with the run view showing which unit ran each step.

Milestone **M2 (after 3b):** two projects run pipelines at the same time, both make progress, neither can read the other's data.

### 15.2 Phase 0: project data isolation (ISS-0416)

| Part | Work | Files | Size |
|---|---|---|---|
| 0a | Narrow `allowed_input_roots` to the data folders and exclude `runs.db`, `config`, `keys`, `logs`, `temp`, `bundles`, `plugins`; screen every path input with `INPUT_FIELDS` and `PATH_ONLY_FIELDS` as well as `*_path` keys | `core/pipeline/engine/artifact_resolver.py`, `api/routes/pipeline.py` | S |
| 0b | Default outputs under a project folder (`var/data/<project>/…`, `var/models/<project>/…`); the ownership check becomes "under my project's folder", the run registry stays as a second check; existing outputs keep working | `core/pipeline/engine/handlers/base_handler.py`, the stage handlers' default paths | M |

Acceptance: two-project tests in `tests/security/test_projects.py` for `resume_from`, `runs.db`, `keys/secrets.key`, `config/settings.json` and another project's output, each refused; existing pipelines unchanged.

### 15.3 Phase 1: nodes, units and the agent (ISS-0417)

| Part | Work | Files | Size |
|---|---|---|---|
| 1a | Worker flags `--gpus`, `--machine-id`, `--pools`; `CUDA_VISIBLE_DEVICES` set before torch is imported; default worker id `<host>-<short uuid>`; pools and unit id in the heartbeat | `engine/orchestration/runner.py`, `worker.py`, `pipeline_bridge.py` | S |
| 1b | `Node` and `ComputeUnit` models with validation (§4.3); `NodeStore` with tables and migration `0033_compute_nodes`; auto layout; `PlanPublisher` writing `compute:plan:{node}` with a version | new `core/pipeline/compute/nodes.py`, `node_store.py`, `plan.py`; `core/platform/database/migrations/versions/0033_compute_nodes.py` | M |
| 1c | Node agent: reads the plan, reconciles, `Launcher` protocol and the `process` launcher (own process group), restart with backoff and crash-loop limit, drain, agent heartbeat with unit states and GPUs; `runner.py node-agent` mode. The registration command keeps starting `pipeline-worker` until 2e: the SSH stop kills the process it started, which would leave an agent's workers running | new `core/pipeline/compute/agent/` (`agent.py`, `launchers/base.py`, `launchers/process.py`) | M |

Acceptance: with a fake process runner the agent starts two units pinned to different GPUs, restarts a killed one, stops restarting after the crash-loop limit, drains a removed one; two units on one host appear as one machine with two workers.

### 15.4 Phase 2: placement, API and UI

| Part | Work | Files | Size |
|---|---|---|---|
| 2a | Step requirements: `resources` gains `gpus`, `nodes`, `pool`, `environment`, `prefer_node`, `require_node`; defaults per job type (`JOB_POOLS`); advanced fields in the stage catalog; the Ray dispatcher keeps reading `gpu` (alias) | `core/engines/runs/models.py`, `engine/scheduler.py`, `engine/stage_catalog.py`, `compute/ray_backend.py` | M |
| 2b | Placer: capacity from heartbeats, candidate filter, best fit, waiting reasons, refusal of impossible steps; per-unit streams with lease recovery; dispatcher sends to the chosen unit; fallback to the shared stream for workers without an agent; re-placement on lease expiry | new `core/pipeline/engine/placement.py`; `orchestration/shared_memory.py`, `pipeline_bridge.py`, `executor.py` | L |
| 2c | API: nodes, units (plan), unit actions, runtimes, reachability; contracts in `api/planned/compute_nodes.py` first; admin role through `auth.action_for`; audit | `api/routes/compute.py`, `api/schemas/compute.py`, `api/planned/` | M |
| 2d | UI: Add compute dialog, nodes list, node view with the Workers editor (validation, live apply), unit status and Restart, Drain, Stop; queue pool and reason columns | `frontend/src/pages/Compute/` (new `AddComputeDialog.jsx`, `NodeView.jsx`, `WorkersEditor.jsx`; `api.js`) | L |
| 2e | Attach flows: this machine (the API starts the agent in its own session), registration and SSH take the plan and start the agent (moved from 1c), SSH stop removes the node's plan so the agent drains its units, then stops the agent; reachability check; auto runtime resolver (process only until phase 4); `ORCHESTRATION_BACKEND` editable with "restart required" | `compute/registration.py`, `compute/cloud/ssh_gpu.py`, `core/platform/runtime_settings.py`, `settings_catalog.py` | M |
| 2f | Metering and cost: `unit_id` in `placement`; unit-hours times the unit rate; shared-GPU rule (§14 question 1); run view shows the unit | `compute/metering.py`, `compute/costs.py`, run view in the frontend | S |

Built (phase 2, branch `feat/compute-placement`). Differences from the table: step requirements are three advanced fields on every stage (`compute_pool` auto/gpu/cpu/deploy, `compute_gpus`, `compute_node`) carried in the node metadata, not new `resources` keys; `nodes` and `environment` wait for phases 5 and 4. The routes went straight to `api/schemas/compute.py` (no `api/planned/` step: the screen and the API were built together). The Placer (`engine/placement.py`) reads live units from worker heartbeats and planned ones from the node store (cached 15 s); with no unit at all the step goes to the shared stream as before. The run view shows the unit under each step's name. The reachability check runs from the API (`POST /compute/machines/reachability`) and from each agent at start (reported in its heartbeat, shown on the node); the API and the agent do not test each other yet. Registration and SSH start `runner node-agent`; SSH stop drains the units (`node-agent --stop-units`).

Acceptance: M1. Tests: plan validation, matching (a GPU step never goes to a CPU unit; an idle GPU unit takes CPU work only with the switch on), impossible-step refusal, a dead unit's step re-placed, legacy worker fallback, three-step pipeline across two units through the artifact store, admin-only routes, frontend editor validation.

### 15.5 Phase 3: projects in parallel

| Part | Work | Files | Size |
|---|---|---|---|
| 3a | Fair share in the Placer (recent GPU-hours per project, then priority, then age); default quotas on the Settings screen; unit reservations (`project_ids`) | `engine/placement.py`, `engine/quotas.py`, `settings_catalog.py`, Workers editor | M |
| 3b | Concurrency test: two projects submit many steps; both progress, reservations hold, neither sees the other's runs or files | `tests/pipeline_engine/test_fair_share.py` | S |

Built (phase 3, branch `feat/compute-fair-share`). The Placer keeps a ticket per step being placed; when free units exist, the steps ahead of it (least recent use, then priority, then age) take the units they fit first, and the step waits with "steps of <project> go first". Use is unit-hours (a GPU unit counts its GPUs, at least one; running steps count as they go, at least one second) in the last `COMPUTE_FAIR_SHARE_HOURS` (default 24; 0 = priority and age only), counted in the API process from the steps it placed, so it restarts from zero with the API. The project and priority come from the quota gate's registered run. Units carry `project_ids` (the Workers editor's "Projects" column): other projects' steps never run there and the project prefers its own units. Default quotas (`COMPUTE_QUOTA_*`) are editable on the Settings screen; they stay unlimited by default so existing installs keep working, against §8.6's "not unlimited by default". Only steps on node-agent units are ordered; the shared stream for workers without an agent stays first come, first served.

Acceptance: M2. The single-API-instance limit is documented; moving claims to Redis is a separate item if more API instances are needed (P5).

### 15.6 Phases 4 to 7

| Part | Work | Size |
|---|---|---|
| 4a | `docker` launcher: one container per unit, `--gpus device=…`, CPU and memory limits, worker image from the backend Dockerfile with `TORCH_EXTRA=cu`; auto chooses it when the plan needs hard limits | M |
| 4b | Engine environments: each engine names an environment (extra, image, venv); units list what they provide; the Placer matches | M |
| 5a | Gang scheduling in the Placer: reserve K units on K nodes or none; aging | L |
| 5b | Multi-node DDP and FSDP: start the step on each unit with `node_rank`, `master_addr`, `master_port`; fail and re-queue as a unit | L |
| 5c | DeepSpeed as a `distributed_strategy`, in its own environment | M |
| 6a | PySpark local mode as a preprocessing engine | M |
| 6b | PySpark against a configured cluster | M |
| 7a | `kubernetes` launcher (faked client in tests) | M |
| 7b | Lambda and RunPod `CloudComputeTarget`s: create, bootstrap over SSH, delete (faked clients; a real account to prove) | M per provider |

Built (phase 4, branch `feat/compute-docker-runtime`):

- **4a:** `agent/launchers/docker.py`: one container per unit of the environment's image (`COMPUTE_WORKER_IMAGE` for `base`), a device request for its GPUs (renumbered from 0 inside, so `--gpus` and `CUDA_VISIBLE_DEVICES` are rewritten), `cpu_cores` and `memory_gb` as hard limits, `init` so SIGTERM drains the worker, `COMPUTE_DOCKER_NETWORK` (`host`), only the platform settings and worker variables in its environment, labels with node, unit and spec for adoption. Files: with `ARTIFACT_STORE=local` the runtime folder is mounted at the same path; with `s3` only `RUNTIME_PATH/units/<unit>`. `auto` resolves to `docker` when a unit sets `gpu_memory_fraction`, `cpu_cores` or `memory_gb` and Docker (with the NVIDIA runtime for GPU units) is set up, else `process` (§7.4 rule 2; rule 1 waits for phase 7). The runtimes list marks `docker` available with what it needs on the node. Checked against the real daemon: start, limits, adoption, a graceful stop (exit code from the worker's SIGTERM handler) and a GPU unit seeing only its GPU.
- **4b:** `compute/environments.py`: engines register `EnvironmentRule`s (step type, setting, value → environment); the controller stores the step's environment as `compute_environment`; a unit runs one `environment` (default `base`; one worker is one interpreter, against §10.3's "lists"); the Placer matches it and refuses a step no unit runs the environment of; the agent starts a process worker with the environment's Python (`COMPUTE_ENVIRONMENT_PYTHONS`) and a container with its image (`COMPUTE_ENVIRONMENT_IMAGES`). No engine registers a rule yet (PySpark and DeepSpeed, phases 5c and 6).
- **UI:** the Workers editor picks the node's runtime (with what it needs and what it resolved to) and each worker's environment.

Built (phase 5a, 5b, #234):

- **5a:** a distributed training step with `num_nodes` K > 1 (`distributed_strategy` not `none`) needs `compute_nodes` K (set by the controller). The Placer gives it the best fitting unit on each of K different nodes, all free at once, or makes it wait ("k of K nodes have a free unit"); fewer than K nodes with a fitting unit, or no units at all (workers without an agent cannot take part), refuse it. Aging: a gang that has waited `GANG_AGING_SECONDS` (300 s) goes ahead of every other step and holds the free units it fits, so small steps cannot starve it; before that it lets them through.
- **5b:** the dispatcher sends one task per rank (payload `gang`: id, rank, size) to its unit's stream, waits for all, returns rank 0's result, and fails the step as a whole when one rank fails (cancelling the others; the executor's retry policy may run it again). A rank whose unit stops reporting makes the whole gang be cancelled and placed again (up to `MAX_REASSIGNMENTS`). On the worker, rank 0 publishes its address (`MW_NODE_ADDRESS`, else its route towards Redis) and a free port at `compute:gang:<id>`; every rank fills `num_nodes`, `node_rank`, `master_addr` and `master_port` into the step settings before it runs (`orchestration/gang.py`). Proven end to end on a real Redis: two workers of two nodes ran one gloo all-reduce step through `distributed.launch`.
- **5c (built for the vision-language trainer, 2026-12-22, ISS-0534):** `distributed_strategy: deepspeed` with a `zero_stage` of 1 or 2 (the `deepspeed` extra; `EnvironmentRule("training", "distributed_strategy", "deepspeed", "deepspeed")`). `distributed.deepspeed_engine` wraps the model; the loop calls `engine.backward` and `engine.step` (the engine accumulates, clips and steps the optimizer and scheduler). The model is held in fp32 with bf16 autocast; checkpoints and resume work (the engine's own checkpoint without the frozen weights; ISS-0533, ISS-0544). Proved on two GPUs (NCCL, SmolVLM-256M, 120 steps, loss 0.0001, 6 of 6 samples right; a resume from step 20 reproduced the loss history). Not built: ZeRO-3 and the text and graph trainers.
- Multi-node outputs need `ARTIFACT_STORE=s3` (§8.5): only rank 0 writes and uploads them.

Built (phase 6, #236):

- **6a:** the preprocessing step has an `engine` setting: `pandas` (the single-process engine, the default) or `pyspark` (`modalities/text/preprocess_spark.py`; since 2026-12-23 `plugins/modelwright-spark/src/modelwright_spark/preprocess.py`, registered by that plugin in `ml/processing_engines.py` with its `spark` environment rule, ISS-0556). The Spark engine runs the same per-document functions as the other (`screen`, `document`, `chunk_rows`, split out of `preprocess.py`) as Spark jobs: JSON-lines inputs are split across partitions, exact duplicates are reduced by key, near duplicates use the same MinHash banding but compare pairwise inside a bucket (a document is dropped when any earlier one is similar, so a chain A ~ B ~ C keeps only A where the single-process filter keeps A and C), and the held-out documents are picked by a seeded hash with the same counts. The driver writes the same files and `stats.json` (with `engine`, `spark_master`). In local mode the session is `local[spark_cores]` with `spark_memory_gb` driver memory; one Spark step runs at a time per process. A monitor thread reports the job's task progress every 2 s and cancels the Spark jobs when the step is stopped. PySpark was the optional `spark` extra; since ISS-0556 it comes with the `modelwright-spark` plugin, and needs Java 17+. The engine names its environment with the rule `preprocessing.engine = pyspark → spark` (built in until ISS-0556, now registered by the plugin), so in shared-memory mode the step runs only on units of the `spark` environment (a venv with the plugin installed, `COMPUTE_ENVIRONMENT_PYTHONS`, or the image built with `--build-arg ENGINE_EXTRA=spark --build-context plugins=../plugins`, which adds a Java runtime and the plugin, `COMPUTE_ENVIRONMENT_IMAGES`).
- **6b:** `SPARK_MASTER_URL` (spark://, yarn, k8s://; empty = local) sends the jobs to a cluster in client mode, with `SPARK_CONF` (`spark.key=value`) entries, read from the `.env` where the step runs (shown on the Settings screen). The executors must read the input at the same path (shared storage) and run a Python with the backend package; the worker (the driver) writes the output. Proven against a real standalone cluster (a master and a worker started from PySpark's scripts) with the same statistics as the single-process engine; YARN and Kubernetes masters are passed through to Spark unproven.

Built (phase 7, branch `feat/compute-kubernetes-launcher`):

- **7a** (since D27 step 3 in `plugins/modelwright-distributed`, kind `compute_runtime`): `kubernetes.py`: one pod per unit in `COMPUTE_KUBERNETES_NAMESPACE`, through the cluster's API (`COMPUTE_KUBERNETES_CONTEXT`, else the in-cluster service account, else the kubeconfig's current context; the `plugin-distributed` extra). The pod runs the environment's image with the worker command (GPUs renumbered from 0, as for Docker), `cpu_cores` and `memory_gb` as requests and limits, the GPU count as `nvidia.com/gpu` (the cluster picks the GPUs, so indices only count), the platform settings and worker variables as its environment, an `emptyDir` as the runtime folder (the runtime needs `ARTIFACT_STORE=s3`), `restartPolicy: Never` (the agent restarts units) and `COMPUTE_KUBERNETES_DRAIN_SECONDS` of grace. A graceful stop deletes the pod with that grace (SIGTERM, the worker drains; its exit code is then unknown), a hard stop deletes it at once; a pod that cannot pull its image counts as exited. Pods carry their node and unit as labels and the unit spec as an annotation, so a restarted agent adopts the running ones. `auto` resolves to `kubernetes` on a node of kind `kubernetes` (§7.4 rule 1); the agent uses the image's Python for container runtimes. Checked on a real kind cluster (v1.38): a unit pod ran and reported its exit code, a running pod was adopted by a new launcher, and a graceful stop let the worker drain before the pod went away.
- **7b** (since D27 step 3 in `plugins/modelwright-cloud`, kind `compute_provider`): `lambda_cloud.py` launches a Lambda instance (`instance_type`, `region`, the SSH key `COMPUTE_LAMBDA_SSH_KEY_NAME`), waits until it is active, then starts the agent over SSH like the `ssh` target, installing `COMPUTE_WORKER_PACKAGE` first (the new host's key is pinned on first contact in the platform's own known_hosts, `compute_known_hosts`, and checked on every later login; its address came from Lambda's API, and a pinned key of an earlier machine at that address is dropped first); terminating drains the worker and deletes the instance. `cloud/runpod.py` creates a pod of `COMPUTE_WORKER_IMAGE` on RunPod's v2 API (v1 was retired on 2026-11-15) whose command is the join command with `--node-id runpod-<name>`, and deletes it to terminate. Both delete the machine again when it never becomes usable. Each target declares its form fields in `GET /compute/cloud/targets`, which the Compute screen renders. Proven against faked HTTP APIs only: no provider account was used.

### 15.7 Tests across phases
- Plan validation: overlaps, fractions, unknown GPU index, shared flag.
- Agent with a fake process runner: start, stop, restart with backoff, crash loop, drain.
- Matching: a GPU step is not taken by a CPU worker; an impossible step fails at submit; idle GPU takes CPU work only when allowed.
- Two workers on one host group as one machine; one token serves several workers.
- Three-step pipeline (preprocess, train, evaluate) across two units with the artifact store.
- Fair share: two projects with many steps each both make progress.
- Two-project isolation (§9.2).
- Auth: every new route needs the admin role.
- Frontend: the Workers editor validation and the Add compute dialog; ESLint ratchet and build.

### 15.8 Risks
- The Docker and Kubernetes launchers were checked on a real daemon and a kind cluster, not on GPU clusters; the Lambda and RunPod targets only against faked APIs until a real account is used.
- Shared GPUs cannot be made fully safe without MIG or containers.
- Gang scheduling and fair share change core scheduler behaviour; they need the concurrency tests first.
- Multiple API instances need the claim state moved out of process memory.
