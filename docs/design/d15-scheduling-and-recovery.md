# D15: Resource scheduling and failure recovery

Purpose: define how the platform estimates what a job needs, decides where and when it runs, watches utilisation and cost, and recovers when workers, networks or the control plane fail.

Status: draft

Related: [d13-training-execution.md](d13-training-execution.md) (checkpoints, control signals), [d14-distributed-orchestration.md](d14-distributed-orchestration.md) (node agents, compute backends), [d16-storage-and-experiments.md](d16-storage-and-experiments.md) (artifact commit, run records), [d09-graph-ir.md](d09-graph-ir.md) (shape inference used for estimates), [d17-security-and-isolation.md](d17-security-and-isolation.md) (quotas as a security control).

---

## 1. Starting point

From `core/pipeline/engine/scheduler.py`, `executor.py`, `control.py` and `core/pipeline/engine/orchestration/`:

- **Readiness.** `PipelineScheduler.get_ready_nodes` returns the nodes whose dependencies are all completed. A strategy then orders them: `FIFOScheduler`, or `PriorityScheduler` with a fixed per-type priority map.
- **Resource gate.** `_apply_resource_constraints` admits a node only if the free CPU and free memory (GB) cover `node_requirements(node)`. A node's needs come from `config.resources` (`cpu`, `memory_gb`), or else from the fixed table `DEFAULT_MEMORY_GB`, for example `model_training: 1.5`, `model_finetuning: 2.0`, with `FALLBACK_MEMORY_GB = 2.0`.
  - There is no GPU dimension, even though `ResourceAvailability` has `gpu` and `disk` fields.
  - The figures are not reservations. The executor re-reads free memory through `resource_provider` and waits up to `resource_wait_seconds` (60 s) while a node is blocked.
- **Retries.** `RetryHandler` has fixed, linear and exponential delay strategies per node. The shared-memory layer has its own retries (`max_retries=3`, `retry_delay_seconds=5`, delayed ZSET).
- **Liveness.** Workers send heartbeats every 5 s, with a TTL of `capacity × 10` s. Stream leases (`lease_seconds=30`) are renewed every `lease/3`, and expired messages are reclaimed with `XAUTOCLAIM`.
- **Delivery.** Delivery is at-least-once. Before running a reclaimed task, the worker checks the stored record for a terminal state, which deduplicates a crash that happened after completion.
- **Controls.** Pause, resume and stop at execution, node and scraper scope, mirrored to the Redis hash `pipeline:controls`. "Stop" is final.
- **State.** `PipelineStateManager` keeps state in Redis with a 1-hour TTL (`RedisStateStorage(ttl=3600)`). It has `create_checkpoint`/`load_checkpoint` for *pipeline state*, not model state.
- **Gaps.** There is no checkpoint-based recovery for training (the trainer deletes its checkpoints), no GPU-aware placement, no quotas, no preemption and no cost tracking.

This document replaces the per-type memory constants with estimates and real allocations. It reuses the lease and heartbeat machinery.

---

## 2. Resource requirement estimation

### 2.1 What we estimate

For a run with a model graph G, recipe R and run spec S:

- **Device memory per rank** (VRAM, or RAM for CPU/MPS): the hard constraint.
- **Host RAM per node:** data loader workers, pinned buffers, CPU-offloaded optimiser state, and checkpoint staging.
- **Disk** for the data cache and local checkpoints.
- **Step time and total duration:** for scheduling decisions and cost.
- **Network volume per step:** for placement on slow links ([d14](d14-distributed-orchestration.md) §6.4).

### 2.2 Analytic model (first pass, from the graph)

The MGIR graph gives parameter counts per node exactly. Shape inference ([d09](d09-graph-ir.md)) gives activation tensor sizes for a given micro-batch, so analytic estimates are possible before any code runs.

Memory per rank, bytes, approximately:

```
M = W + G + O + A + B + K
W = P_local × bytes(param_dtype)                       # weights (sharded by FSDP/TP/PP)
G = P_trainable_local × bytes(grad_dtype)              # grads
O = P_trainable_local × optimiser_bytes               # AdamW fp32: 8 B/param (m, v); + 4 B fp32 master copy if params are bf16
A = Σ_saved activations(micro_batch, seq/resolution)  # from shape inference over nodes that save tensors for backward
    × (1 − checkpointed_fraction)                      # activation checkpointing reduces this
B = framework buffers: CUDA context (~0.3–1 GB), allocator fragmentation (10–20%), NCCL buffers, workspace
K = EMA / teacher / second model copies declared by the training program (d13)
```

Rules of thumb the model should reproduce:
- Mixed-precision AdamW full fine-tuning costs about 16–18 bytes per parameter before activations.
- LoRA reduces G and O to the adapter parameters only.
- FSDP with world size N divides W, G and O by about N, but adds temporary full-parameter gathers per wrapped unit (the size of the largest unit, × 2 if prefetching).

Saved activations per operator are approximated with per-op rules in the component library. Examples: a linear layer saves its input; GELU saves its input; attention with fused SDPA saves O(B·H·S·d), not O(S²). Custom components without rules fall back to "inputs + outputs" and are flagged as low-confidence.

Difficulty: parameter, gradient and optimiser terms are Straightforward. Activation estimates for library ops are Substantial engineering. Accurate estimates for arbitrary custom code are **Research**: the allocator behaves dynamically and kernels choose workspaces at runtime.

### 2.3 Calibration (profiling run)

Analytic estimates are routinely off by 20–50%. Before a large job, or whenever the estimate's confidence is low, the scheduler runs a **calibration job**:

1. Fake-tensor pass (no hardware). Trace the generated module under `torch._subclasses.fake_tensor.FakeTensorMode` / the meta device to confirm shapes and get parameter and output sizes. This runs in the validation sandbox, in seconds.
2. Short real run on one device of the target class:
   - 3–10 steps at the planned micro-batch, with `torch.cuda.reset_peak_memory_stats()`, then `torch.cuda.max_memory_allocated()` and `max_memory_reserved()`, plus step time;
   - optionally `torch.cuda.memory._record_memory_history` for a memory timeline in the UI.
   - For FSDP, run with the target sharding degree if a small gang is available; otherwise extrapolate.
3. Optional micro-batch search: binary search for the largest micro-batch that fits with 10–15% headroom, then solve accumulation steps for the recipe's global batch ([d13](d13-training-execution.md) §2).

Results are stored as a **resource profile** keyed by (graph hash, recipe hash restricted to memory-relevant fields, device class, parallel config). Later runs with the same key skip calibration. The executor's admission check uses `profile.peak × safety_factor` (default 1.15).

Difficulty: Straightforward for single-device. Substantial engineering for multi-GPU calibration and for presenting it in the UI.

### 2.4 Duration and cost estimate

`steps × measured_step_time / scaling_efficiency(world_size, interconnect)`. Scaling efficiency starts from a table per interconnect class (NVLink, PCIe, InfiniBand, Ethernet) and is updated from observed runs. Cost = duration × rate of the allocated resources (§7). The UI shows "≈ 3 h 10 m on 4× A100 (est. $X)" before submission.

---

## 3. Scheduling model

### 3.1 Entities

- **Pool:** a set of nodes with the same administrative policy: `local`, `lab-gpu`, `aws-spot`, `volunteers`.
- **Node:** registered by an agent ([d14](d14-distributed-orchestration.md) §3). Has an inventory and labels.
- **Allocatable units:** CPU cores, RAM GB, individual GPUs by UUID (or MIG slices), and disk GB.
- **Job:** what the scheduler places. A run produces one job per **attempt**. Pipeline data stages are also jobs, usually small.
- **Gang:** the set of resource requests a job needs simultaneously. Example: 2 nodes × 8 GPUs of the same class, the same network zone, and bandwidth ≥ X between them.
- **Allocation:** a granted gang with a **lease** (TTL, renewed by the agents' heartbeats).

### 3.2 Policies

Decision: **build a scheduler or delegate?**

| Option | Pros | Cons |
|---|---|---|
| Own scheduler for all backends | One policy across local, agents and clusters; works with no cluster manager | Gang scheduling, fairness and preemption are hard to get right |
| Delegate entirely (Ray / Kueue / Slurm) | Mature implementations | Behaviour differs per backend; nothing for the bare-agent fleet; cross-backend quotas impossible |
| **Hybrid**: own admission and quota layer + delegate placement inside a backend that has its own scheduler | Consistent quotas, budgets and priorities; we reuse Kueue/Slurm/Ray placement where they exist | Two layers can disagree (a job admitted by us may still wait in Slurm); needs status reconciliation |

**Recommendation: hybrid.** The platform scheduler owns *admission*: which job runs next, given priority, quota, budget and fit. For `LocalPoolBackend` and `AgentBackend` it also owns *placement*. For Ray/KubeRay/Slurm it submits to the backend's scheduler, with a placement hint, and tracks the outcome. On Kubernetes, the platform's quota maps onto Kueue `ClusterQueue`/`LocalQueue` objects, so the two layers agree.

Policy components, in evaluation order:

1. **Eligibility:** the hard constraints. These are device class and VRAM ≥ estimate, precision support, data-locality labels (`trust_level` for private data, [d17](d17-security-and-isolation.md)), image architecture (x86/ARM), and the max wall time inside a node's availability window. Straightforward.
2. **Quota and budget check:** per-user and per-project limits on concurrent GPUs, GPU-hours per period and cost per period. A job over quota waits in `Queued(quota)`, or may be admitted as *preemptible borrowed capacity* if the pool allows borrowing. Straightforward to Substantial.
3. **Ordering:** **priority classes** (`interactive`, `high`, `normal`, `batch`, `background`; these extend today's `TaskPriority`). Within a class, **fair share**: order by the user's or project's recent weighted usage (decayed GPU-seconds), then FIFO by submission time. This replaces today's static `PriorityScheduler` map. Substantial engineering (moderate).
4. **Gang fit:** a job is admitted only if **all** of its gang can be allocated at once (all-or-nothing). Partial allocations are never held, which avoids deadlock between two half-placed jobs. Substantial engineering.
5. **Bin-packing/placement scoring:** among feasible placements:
   - prefer the fewest nodes and the best interconnect for multi-GPU jobs, using NVLink topology from the inventory (*pack*);
   - prefer spreading for small CPU jobs, so GPU nodes stay free (*spread*);
   - avoid fragmenting GPU nodes: don't put a 1-GPU job on an empty 8-GPU node if a partially used node fits.

   Score = weighted sum of fragmentation, interconnect quality, data-cache locality and cost. Substantial engineering.
6. **Backfill:** small, short jobs may run on resources reserved for a waiting large gang, if their estimated end precedes the large job's expected start. This needs duration estimates (§2.4); misestimates are handled by preempting the backfilled job. Substantial engineering.
7. **Preemption:** a higher priority class may preempt lower ones when no feasible placement exists. A preempted job receives `PREEMPT` ([d13](d13-training-execution.md) §4.2), has a grace period (default 120 s) to checkpoint, and then is killed and re-queued with its attempt counter unchanged (preemption is not a failure). Jobs marked `preemptible: false` (for example interactive notebooks) are never preempted, but count double against quota. Substantial engineering.

```mermaid
flowchart TD
  Q[Queued jobs] --> E{Eligible nodes exist?}
  E -- no --> U[Unschedulable: explain why in UI]
  E -- yes --> QB{Within quota & budget?}
  QB -- no --> WQ[Wait: quota]
  QB -- yes --> O[Order by priority class, fair share, age]
  O --> F{Whole gang fits now?}
  F -- yes --> P[Score placements, pick best, create allocation lease]
  F -- no --> PR{Preemptible lower-priority jobs free enough?}
  PR -- yes --> PE[Send PREEMPT, wait grace, reallocate]
  PR -- no --> BF[Reserve for this job; allow backfill of short jobs]
```

### 3.3 Allocation and release

- An allocation is a row in Postgres (`allocations`: job_id, node_id, devices, granted_at, lease_expires_at, state) plus a Redis lease key with a TTL. Postgres is the durable truth. Redis is the fast path for heartbeats.
- Agents renew allocation leases in their heartbeats. If a lease expires, the scheduler considers the resources at risk:
  - it does **not** immediately re-grant them (the job may still be running behind a partition, §5.2);
  - it marks them `suspect` and re-grants only after a fencing step: the agent confirms the kill, or a longer "dead" timeout passes.
- Release happens on the job's terminal state. The agent reports the container's exit, then the scheduler frees the resources and records usage for fair share and cost.
- The executor's `resource_provider` wait loop is replaced by "job waits in queue until admitted". Pipeline data stages use the same path with small CPU/RAM requests, so a data stage cannot starve training of memory.

### 3.4 What replaces `DEFAULT_MEMORY_GB`

The constants become **defaults for stage types that have no estimator** (scraping, preprocessing). Training, fine-tuning and evaluation jobs get estimates from §2. Users can override any request in the run spec; an override below the estimate produces a warning, not a block. The table stays in the stage catalog as `default_resources` so it is visible and editable rather than hard-coded.

**As built (slice 1, ISS-0005):** `core/pipeline/engine/resource_estimate.py` estimates memory for training, fine-tuning,
evaluation and optimization from what is known before the step runs: parameter count from a local `config.json` or a
scratch model's layer sizes, 16 bytes per parameter for full AdamW training and 4 for LoRA or inference, activations
(batch × tokens × (layers × hidden × 20 + vocabulary) × 4 bytes) and 0.7 GB of runtime; for evaluation and optimization,
2.5 × the weights on disk. `node_requirements` reserves the larger of the estimate and `DEFAULT_MEMORY_GB`, caches it in
`node.metadata["resource_estimate"]` with its basis, and an explicit `memory_gb` still wins (a block, not yet a
warning). A step admitted after its upstream steps finished, with no model of its own, is estimated from the nearest
upstream model output, the one the artifact resolver will wire in (`scheduler.upstream_model`). Not yet: GPU memory, and
feedback from measured peaks.

---

## 4. Utilisation monitoring

- **Per node:** the agent samples every 5–10 s: CPU%, RAM, and per GPU: utilisation, memory used, power, temperature, PCIe/NVLink throughput (NVML), and network I/O. Each sample is tagged with node, device and the allocation and run IDs that own it.
- **Per run:** per-rank step time, data-loader wait fraction (from the Runner, [d13](d13-training-execution.md)), and the communication fraction if profiling is on.
- **Derived signals:**
  - *idle allocation*: GPU util < 10% for 15 min while allocated, which suggests a stuck job or a soft-paused run;
  - *data-bound*: high loader wait;
  - *straggler*: rank step time > 1.3× the median;
  - *headroom*: peak memory vs allocation.

  These show up as hints in the UI and can trigger policies, for example auto-release of soft-paused runs after N minutes in shared pools.
- **Storage:** see [d16](d16-storage-and-experiments.md) §6 for the metric storage path. Dashboards for pools and nodes are views over the same time series.
- **Feedback into estimates:** the actual peak memory and step time update the resource profile (§2.3).

Difficulty: Straightforward (NVIDIA). Straggler detection and the derived hints are Substantial engineering (moderate).

**Built (2026-12-19), per step (ISS-0091):** every stage's step is sampled every 5 s while it runs (GPU memory and
utilisation, process CPU and RAM; `core/pipeline/step_resources`, wrapped around each handler by
`compute/metering.with_metering`). The samples are stored per step; the peaks and the machine the step ran on are kept in
the run snapshot, which fills RunStep `memory_used_gb` (GPU peak with GPUs, else RAM) next to the scheduler's
`memory_reserved_gb`. Limits of these figures: ISS-0139.

---

## 5. Failure modes and recovery

### 5.1 Primitives

| Primitive | Mechanism | Exists today? |
|---|---|---|
| **Heartbeats** | Agent → gateway/Redis every 5 s; node `suspect` after 15 s, `dead` after 60 s (configurable per pool; volunteer pools are more lenient) | Yes, for workers (no hardware info) |
| **Leases** | Task stream leases (XCLAIM renewal); allocation leases (new) | Task leases: yes |
| **Fencing tokens** | Each attempt gets a monotonically increasing `attempt` number. Artifact commits and state updates carry it, and stale attempts are rejected. | No |
| **Checkpoints** | Training state to object storage, committed atomically ([d13](d13-training-execution.md) §9) | No (checkpoints deleted) |
| **Idempotent stages** | Stage outputs written to `…/attempt-N/` and committed by manifest; a re-run of a completed attempt is a no-op | Partly (terminal-state check before running a reclaimed task) |
| **Retries with backoff** | Exponential with jitter, max attempts per failure class | Yes (`RetryHandler`, delayed ZSET) |

### 5.2 Failure catalogue

| Failure | Detection | Recovery | Class |
|---|---|---|---|
| **Worker process crash** (Python exception, segfault) | Container exit code via agent | Classify: user-code error (non-retryable, unless marked flaky) vs infrastructure. Infra: retry from the last committed checkpoint on the same or another node. | Straightforward |
| **OOM (device)** | `torch.OutOfMemoryError` caught by the Runner, reported with peak stats | Don't blindly retry. Options, by policy: (a) fail with an explanation and suggestions (smaller micro-batch, activation checkpointing, FSDP); (b) auto-retry with half the micro-batch and doubled accumulation (keeps the global batch, [d13](d13-training-execution.md) §2), at most once, recorded in the run. Update the resource profile. | Straightforward (a), Substantial (b) |
| **OOM (host)** | Kernel OOM killer, cgroup event, exit 137 | Raise the RAM request from the observed peak and retry once | Straightforward |
| **Node crash / power loss** | Heartbeat loss → `suspect` → `dead` | Allocation fenced. The job is re-queued with `attempt+1` and resumes from the last checkpoint. For multi-node gangs, all ranks restart (DDP/FSDP cannot continue with a missing rank unless elastic). | Substantial engineering |
| **Network partition** (agent ↔ control plane) | Heartbeat loss, but the job may still be running | The agent keeps running jobs while its lease is valid. If it cannot renew within the lease TTL, it **self-fences**: checkpoints if possible, then kills the job. The control plane waits until lease expiry + margin before re-granting, so two copies never write the same attempt. Fencing tokens stop a late writer's commit. | Substantial engineering |
| **Partition between ranks** / **NCCL hang** | Collective timeout: `init_process_group(timeout=…)` with async error handling (`TORCH_NCCL_ASYNC_ERROR_HANDLING`); Runner watchdog on "no step progress in T"; NCCL flight recorder dumps for diagnosis (`TORCH_NCCL_TRACE_BUFFER_SIZE`, availability depends on PyTorch version) | Kill the gang, attach the diagnostics to the run, restart from the checkpoint. Repeated hangs on the same node pair → mark that link or node unhealthy and exclude it. | Substantial engineering |
| **Spot / preemptible instance loss** | Cloud termination notice (2 min on AWS, about 30 s on GCP; check per provider) read by the agent from instance metadata | Agent sends `PREEMPT` → emergency checkpoint (async save must finish within the notice) → re-queue on other capacity. If no notice arrives: treat as a node crash. Checkpoint frequency on spot pools is set from the expected interruption rate (shorter intervals). | Substantial engineering |
| **Data source unavailable** (object storage outage, dataset deleted) | Read errors in the loader | Retries with backoff inside the loader; then fail as infra-retryable | Straightforward |
| **Checkpoint corruption / partial upload** | Manifest missing or checksum mismatch | Ignore uncommitted checkpoints; fall back to the previous committed one | Straightforward (with commit protocol) |
| **Control plane restart** (API or scheduler crash, deploy) | n/a | All durable state is in Postgres (runs, attempts, allocations, queue) and in Redis streams (AOF enabled in Compose today). On start, the scheduler reconciles: it lists allocations, asks agents for their running jobs (agents keep running during a control-plane outage, up to their lease, which is renewable via the gateway once it returns), and re-adopts or fences. Today the in-process pool loses running jobs on API restart. Moving training out of the API process (via agents) fixes this. | Substantial engineering |
| **Redis loss** | Connection errors | Redis holds only reconstructable state (queues rebuilt from Postgres `queued` jobs; controls rebuilt from Postgres; metric streams lose a few seconds). Redis is no longer the system of record, unlike today's `RedisStateStorage` with 1 h TTL. | Substantial engineering |
| **Scheduler split-brain** (two instances) | Leader election via Postgres advisory lock or a Redis lock with fencing | Only the leader admits and places | Straightforward |
| **User code infinite loop / no progress** | Watchdog on step progress and the max wall time from the run spec | Stop with reason `timeout` | Straightforward |

### 5.3 Restart semantics for training

- **Restart from checkpoint (default).** Each attempt starts by loading the newest **committed** checkpoint of the run (not of the attempt), including optimiser, scheduler, RNG and data position ([d13](d13-training-execution.md) §8–9). Work lost ≤ checkpoint interval. The UI's loss chart shows the rewind (points after the checkpoint step from the failed attempt are greyed out).
- **Elastic training.**
  - *torchrun elastic* (`--nnodes=MIN:MAX`, `--max-restarts`): when a node leaves, the remaining nodes re-rendezvous and **all** workers restart from the checkpoint at a smaller world size. The run continues without waiting for replacement capacity.
  - *Ray Train fault tolerance* (`FailureConfig(max_failures)`): the worker group restarts from the latest reported checkpoint. Elastic scaling support in Ray Train V2 should be confirmed as of 2026.
  - *Caveat:* a different world size changes the effective global batch unless accumulation is re-solved (the Runner does this, [d13](d13-training-execution.md) §2), and it breaks bitwise reproducibility. FSDP sharded checkpoints must be reshardable on load; `torch.distributed.checkpoint` supports loading into a different sharding.
  - Recommendation: elastic restarts on by default only for pools labelled `interruptible`; fixed-size restarts elsewhere. Substantial engineering.
- **Per-step fault tolerance without a full restart.** Replica groups that drop and rejoin without stopping the others, as in PyTorch's experimental `torchft`. This is an emerging area and is treated as **Research/experimental**; it is not in the MVP.

### 5.4 Retry policy

```yaml
retry:
  max_attempts: 5                # per run, across all failure classes
  per_class:
    infra: {max: 5, backoff: {initial_s: 30, factor: 2, max_s: 1800, jitter: 0.2}}
    oom:   {max: 1, action: halve_micro_batch}     # or: fail
    user_code: {max: 0}
    preempted: {max: unlimited, counts_toward_attempts: false}
  exclude_node_after_failures: 2
```

This merges the existing `RetryHandler` strategies (they become the backoff implementation) with the shared-memory layer's `max_retries` and `retry_delay_seconds`, so there is a single policy instead of two independent retry loops.

### 5.5 Exactly-once artifact commit

At-least-once execution plus an idempotent commit gives exactly-once *visible results*:

1. Every attempt writes under `s3://<bucket>/runs/<run_id>/attempt-<n>/…`. Writes are never shared between attempts.
2. A checkpoint or output is "committed" when the writer inserts a row in Postgres:

   ```sql
   INSERT INTO artifacts (...) VALUES (...)
   WHERE run.current_attempt = n AND run.state = 'running'
   ```

   This is a conditional insert in a transaction; the attempt number is the fencing token. A content manifest with checksums is uploaded before the insert.
3. Consumers (the resume logic, the registry, downstream pipeline nodes) read only committed artifacts.
4. Uncommitted prefixes from dead attempts are garbage-collected after a delay ([d16](d16-storage-and-experiments.md) §7).

Pipeline stages follow the same rule. That makes them idempotent: re-running a stage for an attempt that already committed is skipped, which extends today's "stored record is terminal → ack and skip" check in `SharedMemoryWorker._process_messages`.

---

## 6. Relation to run controls

| Control | Today | Target |
|---|---|---|
| Pause | Soft: the trainer's callback sleeps; the GPU stays held | Soft or release ([d13](d13-training-execution.md) §4.2). Release frees the allocation and the job re-enters the queue with its priority and *age preserved* |
| Resume | Clears the key | Soft: clears the key. Release: re-queue → admission → restore from checkpoint |
| Stop | Final; trainer stops at the next step; model saved | Same, plus an optional "stop without saving". Allocation released |
| (new) Checkpoint now | n/a | Runner saves at the next step boundary |
| (new) Preempt | Built (ISS-0450): the step's stop control makes its trainer checkpoint and end within `COMPUTE_PREEMPTION_GRACE_SECONDS` (else it is cancelled); the executor queues it again to resume from the checkpoint ([d23](d23-compute-nodes-and-workers.md) §8.6) | Scheduler-initiated release pause with a grace deadline |
| (new) Change priority / move pool | n/a | Changes queue position; for a running job, takes effect on the next restart |

Controls are recorded in Postgres (an audit trail: who paused what, when) and pushed through Redis and the gateway to agents ([d14](d14-distributed-orchestration.md) §3.2). Inside multi-rank jobs, rank 0 broadcasts the decision ([d13](d13-training-execution.md) §4.3).

---

## 7. Cost tracking

- **Rates.** Each node, or each resource type in a pool, has a rate: `$/GPU-hour` by GPU model, `$/vCPU-hour`, `$/GB-RAM-hour`, plus optional storage and egress rates.
  - On-prem: set by the operator (amortised hardware + power). Power can optionally be estimated from NVML energy counters × electricity price.
  - Cloud: pulled through a **pricing hook** (provider price-list APIs, or SkyPilot's catalogue if that backend is used). Spot prices vary, so record the price at allocation time.
- **Metering.** Usage = allocation duration × allocated units (not utilisation; idle allocated GPUs still cost). Usage rows are written at allocation release and every N minutes for running jobs (`usage_records` table, [d16](d16-storage-and-experiments.md)). Calibration jobs and failed attempts are charged to the run. The UI splits "wasted" cost (failed attempts, recomputed work after restarts) from productive cost.
- **Attribution.** Every usage row carries user, project, run, attempt and pool. Reports aggregate by any of these.
- **Budgets and alerts.** Budgets per project or user per period, in currency or GPU-hours:
  - **soft limit:** notify (UI, email or webhook) at 50/80/100%;
  - **hard limit:** stop admitting new jobs; optionally checkpoint and release running jobs.
  - Per-run budget: a `max_cost` in the run spec. The scheduler predicts at admission and enforces during the run with the same checkpoint-and-stop flow.
- **Estimates before running** (§2.4) and **actual vs estimate** after, which improves the estimator.

Difficulty: metering and budgets on platform-managed allocations are Straightforward. Cloud billing reconciliation (matching provider invoices, including storage and egress) is Substantial engineering and probably out of MVP scope.

**Built (2026-12-19):** `GET /compute/costs?month=YYYY-MM` (`core/pipeline/compute/costs.py`) reports GPU-hours and
cost per project, metered from what each step recorded (ISS-0185):

- **Placement.** `compute/metering.with_metering` wraps every stage handler, in the API process and on shared-memory
  workers. Before a step runs it records `placement`: machine, worker, the machine's RAM and, for model steps
  (training, fine-tuning, evaluation, optimization, batch inference, graph training), the GPUs the process can see
  (NVML, narrowed by `CUDA_VISIBLE_DEVICES`). The executor copies it onto the node (also when the step fails; from a
  worker it comes back in the task result), so the run snapshot keeps it.
- **Metering.** GPU-hours of a step are its wall-clock time inside the month × its GPU count: allocation, not
  utilisation. A step on a CPU-only machine counts 0. Steps recorded before placements existed are estimated as before
  (one GPU while some machine reported a GPU in the 5-minute samples), and the report gives `estimated_gpu_hours`
  separately. Usage is read from the run snapshots; there is no `usage_records` table yet.
- **Rates.** `COMPUTE_MACHINE_RATES` (`machine_id=rate` entries) prices named machines; the others, and estimated hours,
  use `COMPUTE_GPU_HOUR_RATE`.
- **Budget.** `COMPUTE_MONTHLY_BUDGET` gives `budget_state` (none, ok, warning from 80 %, exceeded) and
  `budget_used_percent`. The API's sampler checks it every 5 minutes and, once per month and level, logs a warning and
  broadcasts a `compute_budget_alert` WebSocket event. It is an alert, not a limit: runs still start.

Missing compared with this section (ISS-0201): a hard limit, per-project and per-run budgets, a `usage_records` table
written while steps run, wasted vs productive cost, per-GPU-model, CPU and RAM rates, electricity estimates.

---

## 8. Capability classification summary

| Capability | Class |
|---|---|
| Parameter, gradient and optimiser memory estimate from MGIR | Straightforward |
| Activation estimate for library ops via shape inference | Substantial engineering |
| Accurate memory prediction for arbitrary custom code without running it | Research |
| Calibration profiling runs, resource profiles, micro-batch search | Straightforward (single device) / Substantial (multi-GPU) |
| Priority classes, FIFO, quotas, budgets | Straightforward |
| Fair share, gang admission, bin-packing, backfill, preemption | Substantial engineering |
| Hybrid admission with Kueue/Slurm/Ray placement | Substantial engineering |
| Heartbeats, leases, fencing, exactly-once artifact commit | Substantial engineering |
| Checkpoint-based restart after worker loss | Substantial engineering |
| Elastic training (resize on failure) | Substantial engineering |
| Per-step fault tolerance without restart (torchft-style) | Research / experimental |
| NCCL hang detection and diagnosis | Substantial engineering |
| Spot interruption handling | Substantial engineering |
| Cost metering, budgets, alerts | Straightforward |
| Cloud invoice reconciliation | Substantial engineering |

## 9. Migration steps

1. Add GPU to `node_requirements` and `ResourceAvailability` usage. Replace `GPUtil` with NVML in discovery. Move `DEFAULT_MEMORY_GB` into the stage catalog as editable defaults.
2. Add analytic estimates for training jobs from the graph and recipe, with fake-tensor validation; show them in the UI before submission.
3. Persist runs, attempts, allocations and usage in Postgres ([d16](d16-storage-and-experiments.md)). Stop relying on Redis state with a 1 h TTL as the record.
4. Turn on training checkpoints, the commit protocol and restart-from-checkpoint for single-node runs.
5. Introduce the scheduler service, absorbing the coordinator: priority classes, quotas, and gang admission for single-node multi-GPU.
6. Add the calibration job, preemption, release pause and cost metering.
7. Add multi-node gangs via Ray/KubeRay with fault-tolerant restart; elastic restarts for interruptible pools.

## 10. Automations (implemented 2026-12-19)

Automations start runs without a person (d21 "Automations", ISS-0176). They are rules, not a job scheduler: a fired
action submits an ordinary run through the orchestrator, which then schedules it like any other.

- **Package** `plugins/modelwright-automations` (the tables, the platform protocol and the loop are in
  `core/features/automations/`): `catalog` (types and form fields), `cron` (five-field UTC cron, next times, words),
  `steps` (checking a step against the catalog, summaries), `store` (tables `automations`, `automation_runs`, Alembic
  0017), `platform` (the protocol over runs, saved pipelines, datasets and the registry;
  `controllers/automation_platform.py` implements it), `engine`, `service`, `scheduler`.
- **Triggers**: `schedule` (fires when a cron time falls between the last check and now; missed times while the server
  was down fire once), `run_completed` (a run of a saved pipeline ended with the chosen outcome since the last check),
  `dataset_change` (a newer version of the dataset, by upload name, with at least `min_new_rows` more rows or files;
  checked on its cron).
- **Conditions**: `no_active_run` (of a pipeline), `quality_checks_pass` (the exact checks of the dataset explorer).
- **Actions**: `run_pipeline` starts the saved pipeline as the project; the run record stays `running` and the actions
  after it run when the pipeline run ends: `promote_if_better` registers the run's model as a new version and promotes
  it when its evaluation metric is at least production's (loss-like metrics: at most), else `kept_for_review`;
  `notify` makes the finished run appear in the project's in-app notifications.
- **Scheduler**: a task started in the API lifespan ticks every 60 s: it advances `running` records whose pipeline
  run ended, then checks every enabled automation and records `last_checked_at` / `last_fired_at`. Resuming a paused
  automation moves `last_checked_at` to now, so schedules missed while paused do not fire. "Run now" evaluates the
  conditions and actions immediately, whatever the trigger.
- **Not yet** (ISS-0180): metric and webhook triggers, a labelled-share condition, email or chat notification
  channels, a service-account identity for `run_as`. With several API replicas each would tick; the scheduler belongs
  in the coordinator once there is more than one API process.
