# D28: Machine detail: the jobs, workers and health of one machine

Status: **phases 1 and 2 implemented** (2026-12-29, branch `feat/machine-detail-view`); the answers to §7 built
(2026-12-29, branch `feat/machine-page-follow-ups`): a compact Machines list, a read-only page for project members,
configurable history retention and the Runs tab's `step` parameter. Phase 3, the worker log tail, is built
(2026-12-29, branch `feat/machine-worker-log`, §9). §8 lists where the build differs from this design. It extends the Compute screen of
[D21](d21-screen-api-contracts.md#compute) and the compute nodes of [D23](d23-compute-nodes-and-workers.md).

## 1. What was asked

> View the jobs, their status and other details for a given machine in the website.

Today a platform admin can see every machine in one row of the Compute screen's **Machines** table, and every live
step in the cross-project **Queue**. There is no way to open one machine and answer the questions an operator asks
when a machine misbehaves:

1. What is it running right now, for which project and run, and for how long?
2. What did it run recently, and which of those steps failed?
3. Are its workers up? Which one restarted, with what exit code?
4. Can it reach Redis and the artifact store? (An agent that starts while the object store restarts logs
   `InternalError` on its reachability probe and keeps running; nothing on the website shows it.)
5. Is it busy, and is its GPU used?
6. What did a worker print?

## 2. Requirements

| # | Requirement | Priority |
|---|---|---|
| M1 | A page per machine, reachable by URL, from the Machines table, the Nodes panel, the Queue's machine cell and a run step's "ran on". | Must |
| M2 | Header: name, machine id, status (online, lost, draining, waiting for agent), last heartbeat, runtime, plan version applied, hardware. | Must |
| M3 | **Current jobs:** steps running on or placed on this machine, with project, run, step, worker (unit), state, start time, elapsed time, reserved memory and a link to the run. | Must |
| M4 | **Workers:** one row per worker (compute unit or plain `pipeline-worker`): state, pid, restarts, last exit code, message, pools, GPUs, current step, last heartbeat; stale heartbeats marked. Restart, Drain, Stop, Start (existing unit actions). | Must |
| M5 | **Reachability:** the agent's last checks (Redis, artifact store, shared data) with their message and time. | Must |
| M6 | **History:** finished steps that ran here, newest first, filterable by status and time window, paged; success/failure counts for the window. | Should |
| M7 | **Usage:** this machine's CPU, memory, GPU and VRAM over the last 24 h (one machine's series of `/compute/utilization`). | Should |
| M8 | **Worker log:** the last N lines of a worker's log, on demand. | Could |
| M9 | Works in all three execution modes: `local` (the API host is the only machine), `shared_memory`, and a plugin backend that implements `machines`. | Must |
| M10 | Platform admins only, like the rest of `/compute/` (`auth.require(principal, "admin")`); audited actions reuse the existing audit events. | Must |

Out of scope: per-project views of machines (projects do not own machines; D23 §8.6 reservations are shown, not
edited here), editing the worker plan (stays in the Workers editor), cost per machine (D23 §11, separate work).

## 3. Starting point (what exists)

| Piece | Where | Reused how |
|---|---|---|
| `GET /compute/machines`: machines grouped from worker heartbeats (`online` / `lost` after `HEARTBEAT_LOST_SECONDS`), hardware, usage, `worker_count`, `active_steps` | `api/routes/compute.py`, `core/pipeline/compute/service.py::machines` | The header and the hardware/usage cards. Extracted into `machine(orchestrator, machine_id)`. |
| `GET /compute/nodes/{id}`: the node's plan, the agent heartbeat (`AgentHeartbeat`: units with `state`, `pid`, `restarts`, `last_exit_code`, `message`; `checks`; `applied_version`; `runtime`) and active steps per unit | `core/pipeline/compute/node_admin.py::one_view` | The Workers and Reachability sections. A node's id **is** the machine id its workers report (`Node.id`), so one id addresses both. |
| `GET /compute/queue`: live steps of every project with `machine_id`, `unit_id`, `pool`, `waiting_reason` | `service.py::queue` | Current jobs = the queue filtered to this machine. |
| `POST /compute/nodes/{id}/units/{name}/actions` (`restart`, `stop_now`, `drain`, `start`) | `node_admin.py::unit_action` | Worker buttons, unchanged. |
| `PATCH` / `DELETE /compute/machines/{id}` (rename, forget a lost machine) | `service.py::rename_machine`, `remove_machine` | Header actions, unchanged. |
| `GET /compute/utilization?metric&hours`: per-machine samples every 5 min, kept 62 days | `core/pipeline/compute/samples.py` | Usage chart; gains a `machine_id` filter. |
| Step placement `{machine_id, worker_id, unit_id, gpu_count, ...}` in `job.metadata["placement"]`, kept in the run snapshot; `run_insights.ran_on(step)` | `core/pipeline/compute/metering.py`, `core/pipeline/engine/run_insights.py` | Source of history; **not queryable**: `run_steps` has no machine column, so "steps on machine X" means scanning every run's JSON snapshot. |
| Worker logs `LOG_PATH/units/<node>__<unit>.log` | `compute/agent/launchers/process.py` | Local to the machine only; nothing ships them. |
| Compute screen: `MachinesTable`, `NodesPanel`, `QueueTable`, `useApiData`, `LineChart`, `StatusDot` | `frontend/src/pages/Compute/` | Same components on the new page. Rows become links. |

Gaps found while auditing (recorded in [`ISSUES.md`](ISSUES.md)):

- **ISS-0685:** `service.machines` counts **every** heartbeat of a machine in `worker_count`, including workers whose heartbeat is
  older than the lost threshold (a drained unit, e.g. `host/w0` after the agent replaced its default worker, keeps
  its heartbeat and is counted). `active_steps` already filters them. The detail page shows them as *stale*; the
  table should not count them.
- **ISS-0686:** agent reachability failures (`AgentHeartbeat.checks`) are only visible in the Nodes panel for nodes that were
  added; a machine that joined with the registration command and was never added as a node shows none.

## 4. Design

### 4.1 Page

Route `/compute/machines/:machineId` (`frontend/src/pages/Compute/MachineDetail/`), inside the workspace settings
pane like `/compute`. Layout, top to bottom:

```
┌ Compute › lab-server-2                              [Rename] [Drain all] [Remove (lost only)] ┐
│ ● online · last heartbeat 4 s ago · runtime process (auto: no Docker) · plan v7 applied        │
│ 64 CPU · 512 GB · 4 × A100 80GB          CPU 31%  MEM 44%  GPU 63%  VRAM 55%                    │
├ Current jobs (2) ───────────────────────────────────────────────────────────────────────────────┤
│ running  Vision experiments · Run #12 · training   gpu0   started 10:02 · 41 m   18 GB  [open]  │
│ queued   NLP · Run #3 · tokenizer                   –     waiting: no free cpu unit       [open]  │
├ Workers ────────────────────────────────────────────────────────────────────────────────────────┤
│ gpu0  running  pid 103436  restarts 0  pools gpu  GPUs 0  step: Run #12 · training   [⟳][⏸][■]  │
│ cpu0  running  pid 103437  restarts 0  pools cpu  –       idle                       [⟳][⏸][■]  │
│ w0    stale    last seen 6 m ago (drained)                                                       │
├ Reachability ── checked 10:41 ──────────────────────────────────────────────────────────────────┤
│ ✓ Redis answers   ✗ artifact store: InternalError on PutObject (retry)   ✓ shared data           │
├ Usage (24 h) [GPU|CPU|Memory|VRAM] ─────────────────────────────────────────────────────────────┤
├ History  [All|Failed|Succeeded] [24 h|7 d|30 d]   62 succeeded · 3 failed ──────────────────────┤
│ failed     NLP · Run #2 · training   gpu0   10:01–10:05   CUDA out of memory …        [open]    │
│ …                                                                    [Load more]               │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

- Current jobs and Workers refresh every 5 s while the tab is visible; History and Usage on demand and every 60 s.
- A lost machine shows the last known values greyed, no usage, and the Remove action.
- A machine that is a heartbeat-only worker (not a node) shows Workers from worker heartbeats only, without
  pid/restarts and without actions, with a hint "Add as node to manage its workers" (opens the Nodes add dialog).
- `[open]` goes to the run (`/dashboard?tab=runs&run=:executionId`, as Lineage links today); a failed step goes to
  `/runs/:executionId/failure`. Selecting the step inside the run needs a `step` query parameter the Runs tab does not
  read yet (small addition).
- In `local` mode there is one machine (the API host); Workers shows the in-process executor; no actions.

Entry points (M1): `MachinesTable` name cell, `NodesPanel` node title, `QueueTable` machine cell, the run step's
"ran on" chip (machine part of `unit_id`).

### 4.2 API

All under the existing admin router (`api/routes/compute.py`), models in `api/schemas/compute.py`, logic in a new
`core/pipeline/compute/machine_detail.py` (L3, no feature imports).

| Endpoint | Response | Notes |
|---|---|---|
| `GET /compute/machines/{machine_id}` | `MachineDetail` | 404 when no heartbeat, node or recorded step names the id. Registered **after** `/machines/registrations` and `/machines/reachability` so those literal paths still match first. |
| `GET /compute/machines/{machine_id}/steps?status=&since=&until=&limit=50&cursor=` | `MachineStepPage` | History (M6). `status` ∈ `succeeded`, `failed`, `cancelled`, `all`. Keyset paging on `(ended_at, execution_id, node_id)`. |
| `GET /compute/utilization?metric&hours&machine_id=` | existing | New optional filter (M7). |
| `GET /compute/machines/{machine_id}/workers/{unit}/log?lines=200` | `WorkerLogTail` | Phase 3 (M8), see §4.5. |

```python
class MachineWorker(Contract):
    worker_id: str                 # "<machine>/<unit>" or a pipeline-worker id
    unit: str | None               # unit name when the worker is a planned compute unit
    state: str                     # agent's report (running, starting, crashed, stopped…) else "healthy"/"stale"
    stale: bool                    # last heartbeat older than HEARTBEAT_LOST_SECONDS
    last_seen_at: datetime | None
    pid: int | None
    restarts: int = 0
    last_exit_code: int | None
    message: str = ""
    pools: list[str]
    gpus: list[int]
    active_steps: int
    current_job_ids: list[str]
    actions: list[Literal["restart", "stop_now", "drain", "start"]]  # empty when not a node unit

class MachineDetail(Contract):
    machine: Machine               # same model as a row of GET /compute/machines
    node: ComputeNodeView | None   # None when the machine is not a node
    status: Literal["online", "lost", "draining", "waiting_for_agent", "agent_lost"]
    workers: list[MachineWorker]
    current: list[QueueEntry]      # queue entries whose machine_id is this machine, plus gang steps with a unit here
    checks: list[ReachabilityCheck]
    checks_at: datetime | None
    counts_24h: dict[str, int]     # {"succeeded": n, "failed": n, "cancelled": n} from run_steps

class MachineStep(Contract):
    execution_id: str
    node_id: str
    project_id: str
    project_name: str
    label: str                     # "Run #12 · training"
    job_type: str
    unit_id: str | None
    status: str
    started_at: datetime | None
    ended_at: datetime | None
    duration_seconds: float | None
    error: str | None              # first line, ≤ 300 chars

class MachineStepPage(Contract):
    items: list[MachineStep]
    next_cursor: str | None
```

`machine_detail.detail(orchestrator, publisher, machine_id, project_names)` composes the existing functions:
`service.machine` (extracted from `machines`), `node_admin.one_view` when the node exists, worker heartbeats from the
dispatcher store for non-node workers and stale ones, `service.queue(...)` filtered by `machine_id` (and by
`placed_units` for gang steps, D23 §8.4), and `RunStore.step_counts_on(machine_id, since)`.

Project names come from `get_identity_store().projects_for(principal)` as in `/compute/queue`; a step of a project the
admin cannot list shows its id.

### 4.3 History storage

`run_steps` gains two nullable, indexed columns, written when a step's status is saved (the placement is already on
the job then):

| Column | Type | From |
|---|---|---|
| `machine_id` | `String(255)`, index `(machine_id, updated_at)` | `placement.machine_id` |
| `unit_id` | `String(255)` | `placement.unit_id` |

Plus `started_at` / `ended_at` on `run_steps` if they are not already derivable from the snapshot (today the row has
only `updated_at`; history needs both for duration). Migration `0038_run_step_placement.py` adds the columns and
backfills them from each run's `snapshot["steps"][*]["placement"]` in batches. Old steps without placement stay null and
do not appear in any machine's history ("unit not recorded", D23 §11).

### 4.4 Decisions

**D1. Page or drawer.** A drawer on the Compute screen keeps the context but cannot be linked from a run or shared in a
chat. A page with its own route can, and has room for history. **Recommendation: page**; the Compute screen rows link
to it.

**D2. Where history comes from.**

| Option | For | Against |
|---|---|---|
| A. Columns on `run_steps` + backfill | Indexed, paged, survives Redis flushes, has project and run | Migration; write path touches the run store |
| B. Scan run snapshots (JSON) per request | No migration | Reads every run of every project; slow and unpageable |
| C. Redis orchestration tasks (`assigned_worker`, `state`) | Already per worker | Not durable, no project or run label, only shared-memory mode, includes demo tasks |

**Recommendation: A.**

**D3. Live updates.** Polling (5 s, `useApiData` with an interval, paused when the tab is hidden) vs a WebSocket topic
per machine. Polling reuses what the Compute screen does and costs a few Redis reads per admin tab.
**Recommendation: polling now**; move to the existing run WebSocket when the queue itself goes live.

**D4. Worker logs (M8).**

| Option | For | Against |
|---|---|---|
| A. On demand: the API writes a request to the plan channel; the agent answers with the last N lines (≤ 64 KB) in a short-lived Redis key | Nothing stored centrally; works behind NAT, like plans | Only while the agent is online; one round trip (≤ 5 s) |
| B. Agent ships logs continuously to the artifact store | Logs of lost machines | Storage and egress for every worker line; secrets in logs leave the machine |
| C. None; show the path on the machine | Free | Does not answer question 6 |

**Recommendation: A, in phase 3**, with the same redaction the run logs use, and only for platform admins.

### 4.5 Failure and edge cases

- **Redis down:** the detail returns the run-store parts (history, counts) and `machine.status: "lost"` with a banner
  "Worker heartbeats are unavailable", like `machines()` logging `RedisError` today, instead of a 500.
- **Stale workers:** shown with `stale: true` and excluded from counts; not removable one by one (removing the machine
  stays the only cleanup, see §3 gaps).
- **Gang steps:** listed on every machine that holds one of their units, with "rank k of n".
- **Renamed machine:** the header shows the display name and the id; URLs use the id.
- **Plugin backends:** `MachineDetail.workers` and `current` come from the backend's `machines` hook when present,
  else empty with a note.

## 5. Security

Admin-only, same `auth.require(principal, "admin")` as the router, except `GET /compute/machines/{id}` and
`…/steps`, which a project member may call for a read-only view of their own projects' steps (§7, answer 3). The log tail (phase 3) is redacted, size-capped, and
audited (`machine_log_viewed`). Nothing in the response exposes `REDIS_URL`, join tokens or credentials; reachability
messages must be passed through `mask_url_credentials` before they are returned (the agent writes them as it found them).

## 6. Build plan

| Phase | Scope | Difficulty |
|---|---|---|
| 1 | `GET /compute/machines/{id}` (header, workers, current jobs, checks); page with those sections; links from Machines, Nodes, Queue; fix `worker_count` to skip stale heartbeats | Straightforward |
| 2 | Migration 0038 + backfill; run store writes placement columns; `GET …/steps`; History section and 24 h counts; `machine_id` filter on utilization and the Usage chart | Straightforward |
| 3 | Worker log tail through the agent (D4 A) | Substantial engineering |

Tests:

- **Backend (`backend/tests/api/test_compute.py`, next to the existing `/compute/*` tests):** the detail for an online node, a lost machine, a heartbeat-only worker,
  `local` mode, and Redis down; queue filtering including gang steps; route order (`/machines/registrations` is not
  taken as an id); history paging, filters and backfill; admin-only (403).
- **Frontend (`frontend/src/pages/Compute/MachineDetail/*.test.jsx`):** sections render from fixtures, stale workers
  are marked, actions are hidden for non-nodes, and the links from the three tables work.

Docs in the same branch: the D21 Compute section (new endpoints), D23 §12.3 (the per-worker line moves to this page),
`01-audit.md` row, and the Status of ISS-0685 and ISS-0686 once fixed.

## 7. Open questions

1. Should the Machines table on the Compute screen keep its live columns, or become a compact list that links here?
2. History retention: keep the placement columns forever (they are small), or prune with the runs?
3. Should a project member (not an admin) see the machine a step of their project ran on, with a read-only view of
   this page limited to their steps?
4. Log tail (phase 3): is 64 KB per request enough, and should a lost machine's last tail be kept?

Answers (2026-12-29):

1. **A compact list.** The Compute screen lists each machine on one row (state, name, hardware, workers and running
   steps) that opens its page; live use and the rename and remove actions are on the page.
2. **Configurable by an admin.** `COMPUTE_MACHINE_HISTORY_DAYS` (Settings › Machines › Machine history; 0 = as long
   as the runs) hides older steps from a machine's history at once and clears their placement columns when the
   orchestrator starts. The steps and their runs stay.
3. **Yes.** A project member opens the machine a step of theirs ran on (the run's "ran on" link) and gets
   `read_only: true`: their projects' live steps, history and 24 h counts, the workers without actions, and no node,
   reachability checks or usage. A machine none of their steps runs or ran on answers 404, as one that does not
   exist.
4. Not answered; phase 3 follows the design: at most 64 KB a request, nothing kept centrally (§9).

## 8. As built (phases 1 and 2)

- **Backend:** `core/pipeline/compute/machine_detail.py` (`detail`, `history`); routes in `api/routes/compute.py`;
  models `MachineDetail`, `MachineWorker`, `MachineStep`, `MachineStepPage` in `api/schemas/compute.py`.
- **Frontend:** `frontend/src/pages/Compute/MachineDetail/` (page, current jobs, workers, usage, history); wording and
  links in `pages/Compute/machineModel.js` (tested in `frontend/tests/computeMachine.test.mjs`); the machine, node and
  worker actions shared with the Compute screen in `pages/Compute/machineActions.js`. Links from the Machines table, the
  Nodes panel (nodes and discovered machines), the Queue's "Runs on" cell and, for platform admins, a run step's
  "ran on" line (`machinePath` in `navigation/objectRoutes.js`).
- **Storage:** the step table is `pipeline_steps` (not `run_steps`). Migration `0038_run_step_placement.py` adds
  `machine_id`, `unit_id`, `started_at` and `ended_at`, indexed on `(machine_id, ended_at)`: `updated_at` is rewritten
  on every save of the run, so it cannot order a history. The backfill reads each run's snapshot in batches of 200 runs.
- **Statuses:** history and counts use the stored step statuses `completed`, `failed`, `cancelled` (the page shows
  completed as "succeeded"); the `status` filter takes `all` or one of them.
- **Reachability time:** the agent runs its checks once at start; `AgentHeartbeat.checked_at` records when, shown as
  `checks_at`. Check messages pass through `mask_url_credentials` for nodes, discovered machines and this page.
- **Current jobs:** queue entries gain `placed_units` (every unit of a gang step) and `started_at` (the step's own
  start, for "running for"). A step still waiting for a unit belongs to no machine, so it is listed only in local mode.
- **Workers:** the in-process executor is one worker `<machine>/api` in local mode. A machine that is not a node shows
  the units its agent reports (with pid and restarts) when it runs one, then its heartbeat workers, all without actions.
- **Drain all** drains each planned unit through the existing unit action; there is no new endpoint.
- **Tests:** `backend/tests/api/test_machine_detail.py` (a file of its own beside `test_compute.py`).
- **Runs tab `step` parameter** (added with the §7 answers): `/dashboard?tab=runs&run=:id&step=:nodeId` marks the step
  in the run's step table and scrolls to it; `[open]` of a step that did not fail links there.

## 9. As built (phase 3: worker log tail)

- **Route:** `GET /compute/machines/{machine_id}/workers/{unit}/log?lines=200` (1 to 2000 lines, at most 64 KB) returns
  `WorkerLogTail` (`text`, `truncated`, `size_bytes`, `source`, `read_at`, or `available: false` with `detail`).
  Platform admins only; audited as `machine_log_viewed`. 404 for an unknown local worker, 409 when no node agent
  reports from the machine (or a plugin backend runs the steps), 504 when the agent does not answer within 10 s.
- **Plan channel** (`plan.py`): the API puts a `LogRequest` in `compute:log-requests:{node}` (by unit id); the agent
  takes the requests at its next pass (every 5 s) and writes each `WorkerLog` to `compute:log-reply:{request}` for
  60 s; the API reads it once. Nothing is stored centrally.
- **Agent** (`NodeAgent.read_log`): asks the unit's launcher for `tail(unit_id, lines)`, so a unit that stopped keeps
  its log. `process` reads `LOG_PATH/units/<unit>.log`, `docker` the container's output; a runtime without `tail`
  (the Kubernetes plugin's) answers why. Reading is `core/pipeline/compute/log_tail.py` (whole lines only).
- **Redaction:** the agent hides the secret values it knows and URL credentials (`logging_config.redact_known`) before
  the text leaves the machine; the API then hides every project's secrets (`redactor_for` of each project: a worker
  runs any project's steps).
- **Local mode:** the in-process worker `<host>/api` shows the API's own log (`LOG_PATH/app.log`), `source: "api"`.
- **UI:** a Log button on each worker whose `MachineWorker.log` is true opens a dialog with the last lines (opened at
  the end), a note on how much is shown and by whom it was read, Refresh and Close. Project members' read-only view
  never offers it.

