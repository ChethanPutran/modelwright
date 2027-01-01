# D14: Distributed compute orchestration

Purpose: define how the platform finds, connects to and runs work on compute (a laptop, GPU servers, clusters, cloud instances, remote desktops and edge devices), and how federated learning differs from distributed training.

Status: draft

Related: [d13-training-execution.md](d13-training-execution.md) (what runs inside a job), [d15-scheduling-and-recovery.md](d15-scheduling-and-recovery.md) (which job goes where, failures), [d16-storage-and-experiments.md](d16-storage-and-experiments.md) (artifacts, metrics), [d17-security-and-isolation.md](d17-security-and-isolation.md) (sandboxing, agent credentials), [d06-high-level-architecture.md](d06-high-level-architecture.md), [d08-technology-choices.md](d08-technology-choices.md).

---

## 1. Starting point

From [01-audit.md](01-audit.md) and the code:

- **In-process worker pool.** `PipelineOrchestrator(num_workers=4)` runs pipeline nodes as asyncio tasks. Blocking stage work, such as training, runs in a thread via `asyncio.to_thread` (`handlers/base_handler.py`).
- **Redis shared-memory orchestration** (`core/pipeline/engine/orchestration/`), enabled with `ORCHESTRATION_BACKEND=shared_memory`:
  - **Transport.** Tasks are `OrchestrationTask` records on the Redis stream `shared-memory:tasks`, read through the consumer group `shared-memory-workers` (at-least-once delivery).
  - **Leases.** A running worker renews its lease with `XCLAIM` every `lease_timeout/3` seconds. Idle messages are reclaimed with `XAUTOCLAIM` once their lease times out.
  - **Lease tokens (ISS-0705).** Every attempt writes a new `lease_token` on the task record when it takes the task on, and writes its outcome only while the record still holds that token and is unfinished (`SharedMemoryStore.write_if_owner`, a WATCH transaction). A worker whose task was taken over or cancelled drops its late outcome, acknowledges nothing and schedules no retry. A worker that finds another token on the record, or that could not renew its lease for a whole lease period, stops the step (the same stop request as a cancel): the step may then run elsewhere, and two copies would write the same outputs.
  - **Retries.** Retries go through the delayed sorted set `shared-memory:delayed`, which the coordinator drains.
  - **Heartbeats.** Each worker writes a `WorkerHeartbeat` every 5 s with `capacity=1`. The heartbeat carries no hardware information.
  - **Bridge to the pipeline engine.** `pipeline_bridge.py` turns each ready pipeline node into a task and polls its state. Progress comes back on the pub/sub channel `shared-memory:progress`.
  - **Docker Compose.** `docker-compose.yml` runs `redis`, `coordinator`, a scalable `worker` service and `api`. The API and workers bind-mount the same `./data` and `./models` directories, because stage outputs are file paths.
- **Resource discovery.**
  - `core/pipeline/execution/resource_manager.py` is a legacy singleton. It reads CPU and RAM through psutil and a GPU count and total memory through `GPUtil`, which wraps `nvidia-smi`. It has never been checked on a GPU.
  - The live scheduler uses CPU and free memory only ([d15](d15-scheduling-and-recovery.md) §1).
- **Not yet available:**
  - multi-process training jobs (one job spanning several workers);
  - a hardware inventory and placement constraints;
  - remote, cloud and edge targets;
  - any network setup beyond "everything can reach Redis and a shared filesystem".

What carries forward is the shape: a lease-based, at-least-once task queue with heartbeats and a coordinator. Two things change:

1. A job becomes a gang of processes, not one handler call.
2. Workers become **node agents** that describe their hardware and launch containers.

---

## 2. Compute targets

| Target | Typical shape | Reachability | Launch mechanism | MVP? |
|---|---|---|---|---|
| Local machine | 1 CPU, 0–1 GPU, the same host as the control plane | Local | In-process pool (today), or the local agent with Docker | Yes |
| Multi-GPU server | 1 host, 2–8 GPUs, NVLink or PCIe | LAN | Node agent → container → `torchrun --nproc-per-node` | Yes (phase 2) |
| Several servers (on-prem) | N hosts, Ethernet or InfiniBand | LAN | Ray cluster, or agents + torchrun multi-node | Phase 3 |
| Existing cluster | Kubernetes or Slurm managed by someone else | Via cluster API | KubeRay `RayJob`/`RayCluster`, Kubeflow `PyTorchJob`, or `sbatch` | Phase 3 |
| Cloud GPU instances | On-demand or spot VMs | Public IP, NAT, or VPC | Provision VM → install agent; or SkyPilot; or the cloud's managed K8s | Phase 3 |
| Remote desktops / workstations | Volunteer GPUs behind home or office NAT | Outbound-only | Agent dials out to the control plane, through an overlay network if peers must talk | Phase 3 (single-node jobs only); multi-node across NAT is experimental |
| Edge devices | Jetson, phones, Raspberry Pi, MCUs | Intermittent, outbound-only | Federated client (Flower) or inference runtime; no DDP | Later (federated module) |
| Heterogeneous mixes | Any combination | Mixed | See §6 | Partly research |

---

## 3. Node agent

### 3.1 Responsibilities

The node agent is a small long-running process (Python first; a Go rewrite later is possible) installed on every machine that offers compute. It grows out of `SharedMemoryWorker`.

1. **Register** with the control plane: its identity, labels, inventory and agent version.
2. **Report** hardware inventory and live utilisation (§4) through heartbeats.
3. **Hold leases** on allocations granted by the scheduler ([d15](d15-scheduling-and-recovery.md)).
4. **Launch jobs** as sandboxed containers ([d17](d17-security-and-isolation.md)). It mounts only the allocated devices, a scratch volume and a data cache, and it injects the rendezvous environment.
5. **Relay** metrics, logs and control signals between job containers and the control plane ([d13](d13-training-execution.md) §10). Job containers do not get control-plane credentials.
6. **Stage data and artifacts:** pre-fetch dataset shards from object storage to a local cache, and upload checkpoints ([d16](d16-storage-and-experiments.md)).
7. **Enforce** time and resource limits, kill on stop, and report exit codes and OOM kills.

### 3.2 Protocol

Decision: **how do agents talk to the control plane?**

| Option | Pros | Cons |
|---|---|---|
| Agents read Redis directly (today) | Already built; no new service | Every agent needs Redis credentials and a network path to Redis. Redis is not designed to be exposed to untrusted networks. Hard to authenticate per agent. |
| Agents call an HTTPS/gRPC "agent gateway", outbound only, with a long-lived bidirectional stream (gRPC or WebSocket) | Works through NAT and firewalls. Per-agent mTLS or token authentication. One place to enforce authorisation. | A new service to build |
| Use Ray as the agent (each machine joins a Ray cluster) | Scheduling, object transfer and actors come for free | Ray clusters assume low-latency, trusted, mutually reachable nodes. Unsuitable for NAT'd remote desktops and edge devices. Ray versions must match across nodes. |

**Recommendation:** an **agent gateway** inside the control plane. Agents connect outbound over WebSocket or gRPC with mTLS, and the gateway writes to Redis internally. Keep the direct-Redis path for trusted LAN deployments and Docker Compose, where it already works. Ray is used *inside* a cluster target (§5), not as the agent mechanism for arbitrary machines.

```mermaid
flowchart LR
  subgraph CP[Control plane]
    API[FastAPI API] --- SCH[Scheduler]
    SCH --- RQ[(Redis: queues, leases, controls, metric streams)]
    GW[Agent gateway] --- RQ
    API --- PG[(Postgres)]
  end
  subgraph N1[GPU server]
    A1[Node agent] --> C1[Job container ranks 0..7]
  end
  subgraph N2[Remote desktop behind NAT]
    A2[Node agent] --> C2[Job container]
  end
  subgraph K[Kubernetes cluster]
    KR[KubeRay operator] --> RC[Ray cluster pods]
  end
  A1 -- outbound mTLS stream --> GW
  A2 -- outbound mTLS stream --> GW
  SCH -- submit RayJob --> KR
  C1 & C2 & RC -- data/checkpoints --> S3[(Object storage)]
```

Messages, gateway to agent: `LaunchJob(manifest)`, `Signal(run_id, PAUSE|STOP|CHECKPOINT_NOW|PREEMPT)`, `Drain`, `UpdateAgent`.

Messages, agent to gateway:
- `Register(inventory)` and `Heartbeat(util, allocations, lease_ids)`;
- `JobEvent(started|exited, code, oom)`;
- `MetricsBatch`, `LogChunk` and `ArtifactCommitted`.

The `RunControls` keys in `control.py` (`execution:…`, `node:…`) gain `run:{run_id}`. The gateway pushes changes to the affected agents rather than having agents poll the Redis hash.

### 3.3 Registration and trust

- An operator generates a one-time join token in the UI. The agent exchanges it for a client certificate (or a scoped long-lived token) and a node ID.
- Nodes carry **labels**: `owner`, `pool`, `trust_level` (`managed`, `personal`, `volunteer`), `network_zone`, `cost_rate`, `interruptible`. The scheduler uses these as placement constraints. For example, a project's private data is never sent to `volunteer` nodes ([d17](d17-security-and-isolation.md)).

Difficulty: agent with Docker launch and heartbeats is Substantial engineering (moderate). Gateway with mTLS and NAT-friendly streaming is Substantial engineering.

**Built (2026-12-19), for today's Redis workers rather than the node agent:** `POST /compute/machines/registrations`
creates a one-time `mwj_` join token (60 minutes; stored as its SHA-256 in `machine_registrations`, migration 0018) and
returns the `pipeline-worker` command with it. The worker sends the token's hash in its heartbeat and waits; the API's
redeemer (`core/pipeline/compute/join.py`, shared-memory mode) redeems it once, records the machine and writes the verdict to
the Redis shared namespace `compute-join`; the worker starts taking tasks only when accepted.

**Access control (ISS-0186, 2026-12-19).** The token also derives a per-machine signing key (HMAC of a fixed label under
the token); the API stores it sealed with the platform key (`SECRETS_KEY`, migration 0019) and the worker derives it
from `MW_JOIN_TOKEN`. The key never travels through Redis.

- The verdict is signed with the machine's key; a worker refuses an "accepted" verdict whose signature does not match,
  so a Redis writer without the token cannot admit a worker.
- Every task result carries an attestation: the registration (token hash), the machine and an HMAC over the task id,
  the machine and the result.
- With `COMPUTE_REQUIRE_REGISTRATION=true`, a worker without a token refuses to start; the dispatcher takes a step back
  from a worker whose heartbeat names no active registration of its machine (cancels the task and sends it again, at
  most three times), and refuses a result whose attestation does not check against an active, unrevoked registration.
- `GET /compute/machines/registrations` lists the tokens (pending, expired, active, revoked); `DELETE
  /compute/machines/registrations/{id}` revokes one: the token can no longer join and the machine's results are refused.
  `GET /compute/machines` has `registered` per machine.

What still depends on Redis ACLs (ISS-0202): anything with the Redis credentials can read every task payload, delete
or reorder tasks, forge refusals and fake progress, and an unregistered worker sees a step's inputs before the API
takes it back. Node labels, certificates and per-machine Redis users are not built.

---

## 4. Resource discovery

| Resource | Source | Notes |
|---|---|---|
| CPU cores, model, flags (AVX-512, AMX, bf16) | `psutil`, `/proc/cpuinfo`, `py-cpuinfo` | Instruction-set flags decide CPU bf16 viability |
| RAM total and available | `psutil.virtual_memory()` | Container cgroup limits must be read too (`/sys/fs/cgroup/memory.max`), otherwise psutil over-reports inside containers |
| NVIDIA GPUs | NVML via `nvidia-ml-py` (`pynvml`): name, UUID, memory total/used, utilisation, power, temperature, compute capability, PCIe gen/width, NVLink state, MIG instances, ECC errors | Replace `GPUtil` (it parses `nvidia-smi` output; slower and less complete) |
| GPU interconnect topology | `nvidia-smi topo -m` (or NVML topology queries) | Decides whether a multi-GPU node suits TP (NVLink) or only DDP/FSDP |
| AMD GPUs | `amdsmi` Python bindings (successor to `rocm-smi`), or `rocm-smi --json` | API stability across ROCm versions should be checked; wrap behind one interface |
| Apple Silicon | `torch.backends.mps.is_available()`, `sysctl hw.memsize`, chip name | Memory is unified, so "VRAM" is a share of RAM. No NVML-like utilisation API; `powermetrics` needs root. Report as "MPS, shared memory". |
| Intel GPUs / other | `torch.xpu` if available | Best effort |
| Disk | `psutil.disk_usage` on the cache volume | Checkpoints and data cache need headroom |
| Network | Interface speeds (`/sys/class/net/*/speed`), presence of InfiniBand/RoCE (`ibv_devinfo`), measured bandwidth and RTT to the gateway and to object storage (periodic small probe); peer-to-peer bandwidth measured on demand before multi-node placement | Measured, not trusted from specs. Probes must be rate-limited. |
| Software | Driver version, CUDA runtime available to containers, container runtime (Docker, Podman), NVIDIA Container Toolkit presence | Drives image compatibility checks |

The inventory is a JSON document stored on the node record in Postgres ([d16](d16-storage-and-experiments.md)). The live utilisation sits in Redis with a TTL. The current `/system/resources` endpoint becomes a view over the node inventory.

Difficulty: NVIDIA and CPU discovery are Straightforward. AMD and Apple are Straightforward to Substantial (fewer APIs, less testing hardware). Network measurement is Substantial engineering.

---

## 5. Cluster backends

### 5.1 How multi-process PyTorch rendezvous works

All multi-GPU and multi-node strategies in [d13](d13-training-execution.md) need every process to know `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, and a reachable `MASTER_ADDR:MASTER_PORT` (or a rendezvous endpoint). Then `torch.distributed.init_process_group(backend="nccl"|"gloo")` is called.

- **torchrun** (elastic launcher). Run on every node:
  ```
  torchrun --nnodes=2 --nproc-per-node=8 --rdzv-backend=c10d --rdzv-endpoint=HOST0:29400 --rdzv-id=RUN_ATTEMPT -m platform_runtime.launch ...
  ```
  - The c10d rendezvous backend hosts a TCPStore on the endpoint host. Each node's agent joins it, ranks are assigned, and workers are spawned.
  - `--nnodes=MIN:MAX` with `--max-restarts` enables elastic membership. On a membership change, **all** workers restart and must resume from a checkpoint.
  - Every node must reach the endpoint's TCP port. For NCCL, every node must also reach every other node on the ports NCCL picks.
- **Ray Train** (`TorchTrainer` with a `ScalingConfig(num_workers=..., use_gpu=True, resources_per_worker=...)`):
  - Ray places worker actors with a placement group, which gives gang allocation.
  - It sets up the torch process group itself, using rank 0's address as the master.
  - It runs the per-worker training function and collects `ray.train.report(metrics, checkpoint=...)`.
  - Fault tolerance (`FailureConfig(max_failures=...)`) restarts the worker group from the latest reported checkpoint.
  - Ray Train's API was reworked ("Train V2") in 2025. The exact elastic and fault-tolerance surface as of 2026 should be confirmed during implementation.

### 5.2 Choice of cluster layer

| Option | Good for | Weak for |
|---|---|---|
| **Own agents + torchrun** | Simple fixed fleets; no extra runtime; works for remote desktops with an overlay network | We build gang placement, restarts and data staging ourselves |
| **Ray cluster (+ Ray Train)** | Multi-node gang scheduling (placement groups), autoscaling, fault-tolerant restarts, Ray Data for distributed preprocessing ([d11](d11-data-pipeline-architecture.md)), hyperparameter search (Ray Tune) | Needs a trusted, low-latency network among nodes and matching Ray/Python versions. Another distributed system to operate. Inspecting state when it fails is harder. |
| **Kubernetes + KubeRay** | Organisations with K8s; reproducible pods; GPU operator; quotas via Kueue; autoscaling node pools in the cloud | Operational weight; overkill for one workstation |
| **Kubernetes + Kubeflow Training Operator (`PyTorchJob`)** | K8s-native torchrun jobs without Ray | Training-only; no Ray Data/Tune; the operator's API has been evolving (Trainer v2). Verify the current state. |
| **Slurm** | University and HPC clusters, where users cannot install K8s | Batch-queue latency. Ray on Slurm needs scripts. Jobs see a node allocation, not a service. |
| **SkyPilot** (as a cloud launcher) | Provisions cheapest available GPUs across clouds, with spot recovery; can launch Ray or torchrun | Another layer; less control over the run lifecycle |

**Recommendation (consistent with the shared architecture baseline):**

- **Single node** (the local machine or one multi-GPU server): node agent + container + `torchrun --standalone`. No Ray is needed, so laptop installs stay light.
- **Multi-node**: **Ray** as the distributed runtime, launching DDP/FSDP via Ray Train.
  - On bare machines: the platform bootstraps a Ray cluster across agents it controls. The head runs on one allocated node, so each job gets its own cluster; or a long-lived cluster per pool.
  - On Kubernetes: **KubeRay** `RayJob` per run, with **Kueue** for quotas and gang admission ([d15](d15-scheduling-and-recovery.md)).
- **Slurm**: an adapter that submits `sbatch` scripts running `srun torchrun …` (no Ray). Status comes from `sacct`/`squeue`; metrics come through a lightweight agent started in the job step.
- **Cloud**: phase 3 starts with "bring your own VM + agent". Then add a provisioning adapter, either direct cloud SDKs for one provider or SkyPilot for many. Spot instances are labelled `interruptible`.

All of these sit behind one **ComputeBackend** interface:

```python
class ComputeBackend(Protocol):
    def capabilities(self) -> BackendCaps: ...                 # max nodes, gpu types, supports_gang, supports_preempt
    def submit(self, job: JobManifest, placement: Placement) -> BackendHandle: ...
    def signal(self, handle: BackendHandle, sig: ControlSignal) -> None: ...
    def status(self, handle: BackendHandle) -> BackendStatus: ...
    def cancel(self, handle: BackendHandle) -> None: ...
    def logs(self, handle: BackendHandle, since: datetime) -> Iterator[LogChunk]: ...
# implementations: LocalPoolBackend (current in-process pool), AgentBackend (agents+torchrun),
#                  RayBackend, KubeRayBackend, SlurmBackend, (later) SkyPilotBackend
```

The training container image and `platform_runtime.launch` entry point are identical across backends ([d13](d13-training-execution.md) §11). Only who starts the processes and who sets the rank environment differs.

Difficulty: LocalPool and single-node Agent backends are Straightforward. Ray and KubeRay backends are Substantial engineering. Slurm is Substantial engineering (moderate). Multi-cloud provisioning is Substantial engineering.

---

## 6. Networking

### 6.1 Collective communication

- **NCCL** for NVIDIA GPU collectives. It needs direct TCP or RDMA reachability between all ranks, on ports it chooses (configurable range). Set `NCCL_SOCKET_IFNAME` to pin the right interface on multi-homed hosts. InfiniBand and RoCE give large gains for FSDP/TP; plain 1–10 GbE is the bottleneck for DDP on large models.
- **RCCL** for AMD (NCCL-compatible API through PyTorch's `nccl` backend on ROCm builds).
- **Gloo** for CPU training and as a fallback. It is much slower for GPU tensors.
- **Mixed vendors in one process group:** not supported in practice. NCCL and RCCL cannot form one communicator. Mixed NVIDIA/AMD jobs would need Gloo through host memory, or a non-collective scheme (§6.4).

### 6.2 Remote desktops, NAT and firewalls

NCCL assumes symmetric reachability. Home and office machines usually allow only outbound connections.

| Option | How | Trade-offs |
|---|---|---|
| Relay all traffic through the control plane | Not viable for gradients | Bandwidth and latency far too high |
| **WireGuard overlay** (self-managed) | Each node gets an overlay IP; NCCL binds to the `wg0` interface | Encrypted, fast kernel path; key distribution and NAT hole-punching are ours to solve |
| **Tailscale / Headscale** (WireGuard-based mesh with NAT traversal, DERP relays as fallback) | Agent joins the tailnet at registration; NCCL uses the tailnet interface | Easy NAT traversal. Relayed (DERP) paths are slow, so detect and exclude them for collectives. Tailscale is a third-party service; Headscale is the self-hosted control server. |
| ZeroTier / Nebula | Similar overlays | Equivalent choices |
| Reverse SSH tunnels | Per-port tunnels | Brittle; does not scale to NCCL's port use |

**Recommendation:** for multi-node jobs involving non-datacentre machines, use an optional **WireGuard-based overlay**: Tailscale for simplicity, Headscale for self-hosting. The agent measures peer bandwidth and RTT over the overlay before placement. Any pair on a relayed path, or below a bandwidth threshold, is not placed in the same synchronous gang. Datacentre nodes use their native network.

Encryption cost: WireGuard adds CPU overhead and caps throughput well below InfiniBand. Collectives over an overlay suit DDP of small and medium models, local-SGD schemes (§6.4) and federated learning, not FSDP of large models.

### 6.3 Data and artifact traffic

All jobs read datasets and write checkpoints through object storage (S3/MinIO, [d16](d16-storage-and-experiments.md)) with an agent-side cache. The shared `./data`/`./models` bind mount in `docker-compose.yml` stays only for the local Compose profile. Remote nodes must not depend on a shared POSIX filesystem.

### 6.4 Heterogeneous distributed training: feasibility

"Heterogeneous" covers three different situations. Each has a different answer.

**(a) Mixed GPU generations or sizes in one site** (for example an RTX 3090 + A100 + T4 on a LAN).

- With synchronous DDP, every step waits for the slowest rank, and the global batch must fit the smallest memory. Throughput falls to roughly N × slowest device.
- Options:
  1. **Homogeneous grouping (recommended default).** The scheduler places a gang only on devices of the same class (same model, or same memory and compute tier). Different classes serve different jobs, or different trials of a sweep. Straightforward.
  2. **Uneven per-rank micro-batch sizes** in proportion to measured throughput, with gradient weighting so the average is still correct (weight by sample count). Uneven per-rank batches work in DDP as long as gradients are weighted; it is the platform's job to compute the weights. Substantial engineering; gains are moderate.
  3. **Capability-aware pipeline stage placement.** Put more layers on faster or larger devices. Stage balancing with heterogeneous devices and a cost model is studied in the literature (for example in heterogeneity-aware pipeline schedulers). Applying it automatically to arbitrary MGIR graphs is **Research**.
  4. **Mixed precision mismatch.** A T4 has no bf16; the whole gang must use fp16 or fp32. The validator enforces the lowest common precision.

**(b) Bandwidth asymmetry or WAN** (machines in different buildings or homes, 10–1000 Mbit/s).

- Synchronous all-reduce of a full gradient every step is infeasible for anything but tiny models. A 1B-parameter bf16 gradient is 2 GB per step.
- Options:
  1. **Local SGD / DiLoCo-style training.** Each worker, or each well-connected island, runs H inner steps (hundreds) with its own optimiser. It then synchronises a parameter delta ("pseudo-gradient") with an outer optimiser (for example Nesterov momentum). Published results (DiLoCo, 2023; OpenDiLoCo and later streaming and quantised variants) show communication reduced by orders of magnitude at a modest quality cost for LLM pre-training. Implementing it as a `TrainingProgram` plus an outer-sync service is Substantial engineering. How the quality transfers to other model families (diffusion, GNNs) is **Research**.
  2. **Asynchronous SGD / parameter server.** Stale gradients harm convergence; we do not recommend it for general use.
  3. **Gradient compression** (PowerSGD, top-k, 8-bit or 1-bit). PyTorch DDP has communication hooks, including PowerSGD. It helps on 1–10 GbE, not enough for WAN on its own. Substantial engineering to expose safely.
  4. **Hierarchical:** fast all-reduce inside an island, slow local-SGD-style sync between islands. Substantial engineering to Research.

**(c) Unreliable volunteer nodes** (they join and leave). Needs elastic membership plus (b). Systems such as Hivemind (decentralised averaging) and SWARM parallelism explored this. Production robustness for general workloads is **Research**. Also, the trust problem (a volunteer can send poisoned updates) overlaps with federated learning's Byzantine-robust aggregation.

**Stragglers** (all cases): monitor per-rank step time (agent metrics) and flag ranks that are consistently more than X% slower. Remedies: exclude the node at the next restart (elastic), rebalance micro-batches (option a.2), or switch to local-SGD.

**Recommendation:**
- The platform guarantees **homogeneous synchronous gangs**: the scheduler groups by device class and network zone.
- It offers **DiLoCo-style local-SGD as an experimental built-in program** for WAN and heterogeneous settings.
- It labels uneven batch balancing and automatic heterogeneous pipeline placement as research features behind flags.
- The UI shows a predicted step time and communication fraction for any proposed placement, so users see why a mixed gang is a bad idea before running it.

---

## 7. Federated learning (separate module)

Distributed data-parallel training and federated learning (FL) are different things.

| Aspect | DDP / FSDP | Federated learning |
|---|---|---|
| Data location | Platform moves data to compute (object storage → nodes) | Data **stays on the device or site**; only model updates leave |
| Who owns the nodes | The platform operator | Clients: hospitals, phones, partner organisations |
| Data distribution | IID shards by sampler | Non-IID, unbalanced, client-specific |
| Synchronisation | Every step, all-reduce, all ranks always present | Rounds; a sampled subset of clients; clients drop out |
| Trust | Ranks trust each other | Server and clients partially distrust each other; privacy needs (secure aggregation, differential privacy) |
| Failure model | A rank failure → restart the gang | Dropouts are normal; aggregation proceeds with whoever reports |
| Network | Datacentre / LAN | WAN, intermittent, metered |
| Algorithms | SGD/Adam on the global batch | FedAvg, FedProx, FedAdam/FedYogi, SCAFFOLD, personalised FL |

### 7.1 Design (later phase)

- **Framework:** **Flower** (`flwr`), recommended for its framework-agnostic clients, its server strategies (FedAvg, FedProx, FedAdam and others), its simulation mode for development, and its support for secure aggregation (SecAgg+) and differential privacy wrappers. Alternatives:
  - NVIDIA FLARE: strong for enterprise and healthcare, heavier.
  - FedML: broad, but the platform direction is less clear.
  - PySyft: privacy-research oriented.
  - TensorFlow Federated: tied to TF.
- **Integration:**
  - A **FederatedRun** is a separate run type. It has a model graph (the same MGIR and codegen), a **client training recipe** (local epochs, optimiser), a **server strategy recipe** (aggregator, client fraction, rounds, min clients) and a **client population**, not a run spec.
  - The platform hosts the Flower server (SuperLink in Flower's newer architecture) as a job.
  - Clients run a platform-provided Flower client (SuperNode) that wraps the generated model and a data adapter reading **local** data. The data adapter is configured on the client; the platform never sees the data.
  - Edge clients that cannot run Docker run a slim Python client, or export to a mobile runtime. Mobile on-device training is **Research**/Substantial, depending on the model.
- **Privacy and robustness:**
  - Secure aggregation (masking so the server sees only the sum) is Substantial engineering using Flower's implementation; it adds rounds and dropout handling.
  - Differential privacy (client-level DP-FedAvg with clipping + noise) is Substantial engineering and has an accuracy cost.
  - Byzantine-robust aggregation (trimmed mean, Krum) is Substantial engineering. Its guarantees under non-IID data are **Research**.
- **Non-IID handling:** FedProx/SCAFFOLD/personalisation layers as strategy options; per-client evaluation dashboards. Choosing the right method for a given dataset is still empirical (Research).
- **Simulation mode:** run N virtual clients on one machine (Flower simulation uses Ray) with synthetic non-IID partitions of a central dataset. This lets users design FL experiments before deploying to real clients. Straightforward with Flower.

---

## 8. Evolution of the existing Redis shared-memory orchestration

| Today | Next | Later |
|---|---|---|
| `OrchestrationTask` = one pipeline node | Keep for **data/workflow stages** (scraping, preprocessing, evaluation) | Same |
| `SharedMemoryWorker` (Redis consumer, `capacity=1`) | Becomes the **node agent** core. Heartbeat gains `inventory` and `utilisation`; capacity becomes resource-shaped (`{cpu, mem_gb, gpus:[uuid...]}`) | Agent connects via the gateway rather than Redis for untrusted networks |
| Redis stream `shared-memory:tasks` (any worker takes any task) | Per-pool streams, plus **scheduler-assigned** tasks: the scheduler picks the node and writes to that agent's queue `agent:{node_id}:inbox`, so GPU jobs land where resources were reserved | Multi-node jobs submitted to the Ray/KubeRay backend; Redis only carries the run's control and metric streams |
| Lease renewal via `XCLAIM` | Kept, and extended with **allocation leases** (a node's GPUs belong to job X until lease expiry) | Same |
| `shared-memory:progress` pub/sub | `run:{id}:metrics` and `run:{id}:events` streams (persisted with MAXLEN, replayable) | Same |
| Bind-mounted `./data`, `./models` | Object storage with agent cache; the bind mount only for the local profile | Same |
| Coordinator (retries, stale workers) | Merged into the scheduler service ([d15](d15-scheduling-and-recovery.md)), which also owns allocations | HA scheduler with leader election (Redis lock or Postgres advisory lock) |
| `controls` hash `pipeline:controls` | Adds the `run:` scope; gateway pushes to agents | Same |

Data jobs started from the data screens (Hub import, labeling suggestions, saving labels as a dataset version) are
orchestrator job types since ISS-0200 (`dataset_import`, `labeling_suggestions`, `labeling_dataset_version`; configs in
`core/engines/datasets/data_job_configs.py`, handlers in `core/features/stages/data_jobs.py`, started by
`controllers/data_jobs_controller.py` as one-step runs in the request's project). They are internal: not in the stage
catalog. As steps they show on the Jobs screen, are admitted by the scheduler's memory reservation, run on
shared-memory workers (each job opens its own data stores, since a worker runs a step in a new event loop), and a
restart marks their runs and jobs `interrupted` like any step (a running Hub import's `dataset_imports` row becomes
`failed`). Stop is cooperative (`BaseHandler.cooperative_stop`: the work ends at its next progress report and cleans
up, and a step that fails after a stop request is recorded as stopped); the labeling jobs pause in their worker
thread (`core/platform/job_progress.py`); a Hub import refuses pause (`BaseHandler.can_pause = False`, 400) because a
held download would time out. They are not resumed after a restart: the user starts them again.

The pipeline executor's `set_node_dispatcher` hook is where the new scheduler plugs in. A training node in a pipeline produces a **Run** submitted to the scheduler, and the pipeline node waits on that run's terminal state. This keeps the pipeline engine as the workflow layer. It no longer runs training in its own thread.

---

## 9. Capability classification

| Capability | Class |
|---|---|
| Local and single multi-GPU server execution with containers | Straightforward |
| Node agent with inventory (CPU/NVIDIA), heartbeats, Docker launch | Substantial engineering (moderate) |
| Agent gateway with mTLS through NAT | Substantial engineering |
| AMD / Apple discovery and execution | Substantial engineering (test hardware) |
| Ray cluster backend, KubeRay backend with Kueue | Substantial engineering |
| Slurm backend | Substantial engineering |
| Cloud provisioning (single provider), spot handling | Substantial engineering |
| Overlay networking for remote desktops | Substantial engineering |
| Homogeneous grouping for mixed fleets | Straightforward |
| DiLoCo-style low-communication training | Substantial engineering (LLMs), Research (other model families) |
| Automatic heterogeneity-aware pipeline placement | Research |
| Volunteer/decentralised training with untrusted peers | Research |
| Federated learning via Flower (simulation, real clients) | Substantial engineering |
| Secure aggregation, DP, robust aggregation in FL | Substantial engineering; guarantees under non-IID are Research |
| On-device training on phones and MCUs | Research / Substantial engineering depending on model size |
