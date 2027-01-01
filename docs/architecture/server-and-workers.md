# Servers and workers

How Modelwright runs a pipeline across machines: what each process does, what happens to a step between **Run** and its
result, and what the system does when a worker, a machine or the network fails.

- **Written from the code** on 2027-01-01 (`main` at `481e68d7`). Timings are the defaults in the code.
- **Planned** marks what is designed but not built. `ISS-NNNN` is a row in the
  [issue list](../design/ISSUES.md).
- Paths that start with `engine/` or `compute/` are under `backend/src/backend/core/pipeline/`; those that start with
  `core/` are under `backend/src/backend/`.

## In short

- One **API process** decides everything: which step is ready, whether it may start, and which machine gets it.
- **Redis** carries the work and the signals. **Workers** pull work from it; the API never connects to a worker.
- Files travel through the **artifact store**, run history lives in the **database**.
- Delivery is **at least once**. A lease says who holds a step, and a token per attempt stops a late worker from
  overwriting the result of the worker that replaced it.
- The API process and Redis exist once each. If either stops, no new step starts.

## 1. The big picture

```mermaid
flowchart TB
  UI["Browser"] <-->|"HTTP, WebSocket"| API
  subgraph server["Server"]
    DB[("Database<br/>runs, plans, tokens")] <-->|"history"| API["API process<br/>orchestrator, executor, placer"]
    API -->|"build and run models"| DR["Deploy runner<br/>holds the Docker socket"]
    API <-->|"tasks and plans out,<br/>results and progress back"| R[("Redis<br/>tasks, leases, signals")]
    S[("Artifact store<br/>S3 or folder")]
    CO["Coordinator"] -->|"releases delayed retries"| R
  end
  subgraph node["Each worker machine"]
    W["Workers<br/>one per compute unit"]
    NA["Node agent"] -->|"starts, drains, restarts"| W
  end
  R <-->|"tasks, leases, results"| W
  R <-->|"plan, heartbeat"| NA
  S <-->|"inputs, outputs"| W
```

| Part | What it does | State it owns | Code |
|---|---|---|---|
| API process | Serves the UI, walks the pipeline graph, checks quotas, places steps, waits for results | Active runs and unit claims, in memory | `engine/orchestrator.py`, `engine/executor.py`, `engine/placement.py` |
| Redis | Task streams, task records, heartbeats, run controls, node plans, live progress | All work in flight | `engine/orchestration/shared_memory.py` |
| Database | Run history, steps, metrics, node plans, registrations, secrets | Everything that must outlive a restart. SQLite by default, Postgres through `RUN_STORE_URL` | `engine/run_store.py`, `compute/node_store.py` |
| Artifact store | Step inputs and outputs under `runs/<execution>/<node>/<output>` | Files | `core/platform/storage/` |
| Coordinator | Every 5 s, puts delayed tasks whose time has come back on their stream, and logs silent workers | None | `engine/orchestration/coordinator.py` |
| Node agent | Keeps the workers of one machine equal to its plan | A state file per worker | `compute/agent/agent.py` |
| Worker | Runs one step at a time | The step it holds | `engine/orchestration/worker.py` |
| Deploy runner | The only process with the Docker socket in Compose; builds and runs model servers | None | `core/features/deployment/runner.py` |

The API starts a coordinator of its own. Compose runs a second one, which is safe: removing a task from the delayed
set succeeds for only one of them.

### Where steps run

`ORCHESTRATION_BACKEND` chooses. The executor, quotas and run history are the same for all of them.

| Value | Steps run in | Use it for |
|---|---|---|
| `local` (default) | Threads of the API process | One machine, development |
| `shared_memory` | Workers on Redis, the subject of this document | Several processes or machines |
| `ray` | Tasks of an existing Ray cluster, with the `distributed` plugin | A cluster you already run |

## 2. The life of a step

```mermaid
sequenceDiagram
  autonumber
  participant U as Browser
  participant A as API process
  participant R as Redis
  participant W as Worker
  participant S as Artifact store
  U->>A: POST /pipelines/execute
  A->>A: save the run, find ready steps
  A->>A: check memory and quota, wire inputs
  A->>A: choose a unit
  A->>R: store the task record, add it to the unit's stream
  W->>R: read the next message (this starts the lease)
  W->>R: write "running" with a new lease token
  W->>S: download missing inputs
  loop every 10 s
    W->>R: check the record, renew the lease
  end
  W-->>R: progress (pub/sub)
  R-->>A: progress
  A-->>U: live update (WebSocket)
  W->>S: upload outputs
  W->>R: write the result if the token is still its own
  W->>R: acknowledge the message
  A->>R: poll the record every 0.5 s
  A->>A: save the step, start the next ones
```

1. **Submit.** The controller turns the canvas graph into jobs. The orchestrator gives the run an id and a number, saves
   it in the database, and starts a task that walks the graph.
2. **Ready.** A step is ready when every step it depends on has completed. Steps paused or stopped by the user are held
   back or skipped here (`engine/control.py`).
3. **Admit.** The scheduler compares the memory the step needs, estimated from its model and batch or a default per
   job type, with what is free **on the API's machine**, even when
   another machine will run the step (ISS-0721). The quota gate then checks the project's concurrent steps, memory and GPU-hours: it
   admits the step, makes it wait, or refuses it with a reason (`engine/scheduler.py`, `engine/quotas.py`).
4. **Wire.** The resolver fills the step's input fields from the outputs of earlier steps
   (`engine/artifact_resolver.py`).
5. **Place.** The placer picks a compute unit (section 3). While no unit is free, the step waits and the run log says
   why.
6. **Send.** The job becomes a JSON task in a Redis record, plus a message on the stream of the chosen unit.
7. **Run.** The worker takes the message, writes a new lease token on the record, downloads inputs it does not have,
   hashes them, and runs the stage handler in a thread.
8. **Report.** Progress goes over Redis pub/sub to the API and on to the browser. It is not stored: a message sent while
   the API is away is lost, the result is not.
9. **Finish.** The worker uploads outputs, writes the result, then acknowledges the message. The API polls the record,
   saves the step, and looks for the next ready steps.

**Steps run in waves.** The executor starts all steps that are ready together and waits for the whole group before it
looks again. A step whose own inputs are done still waits for unrelated steps of the same group. In a test with a
0.5 s step, a 6 s step and a step that needs only the first, the third began when the 6 s step ended (ISS-0716).

**Stop and pause.** Requests are written to the Redis hash `pipeline:controls`. Running steps look at it at safe points,
such as between training batches. A thread cannot be killed, so a step that never reaches a safe point runs on.

## 3. Machines, units and placement

A **node** is a machine. A **compute unit** is one worker on it, with its own GPUs, pools and limits. A node's **plan**
is its list of units.

### The node agent

The agent runs on the worker machine and only makes outgoing connections. Every 5 s it reads its plan from Redis,
compares it with the workers that run, and acts:

| It sees | It does |
|---|---|
| A unit with no worker | Starts one |
| A worker whose unit was removed | Drains it: the worker finishes its step, then exits |
| A unit whose settings changed | Drains the old worker, then starts the new one |
| A worker that died | Restarts it after 2 s, doubling up to 60 s |
| 5 deaths within 10 minutes | Stops restarting until the unit's settings change |

Workers run in their own sessions. Restarting the agent or the API does not stop them, and the next agent adopts them
through its state files. Without a plan, the agent runs one worker with every GPU, or one per GPU plus a CPU worker with
`--layout auto`.

**Runtimes.** A unit runs as a process, a Docker container or, with the `distributed` plugin, a Kubernetes pod. CPU and
memory limits are advisory for processes and enforced for containers. `auto` picks Docker when the plan needs hard
limits and Docker can provide them.

### Choosing a unit

The placer (`engine/placement.py`) combines the units that report in heartbeats with those in stored plans.

1. **What the step needs:** a pool (`gpu`, `cpu` or `deploy`), GPUs, memory, perhaps a named node, and an environment.
   Model work goes to `gpu`, deployment to `deploy`, everything else to `cpu`, unless the step says otherwise.
2. **Which units fit:** right pool, enough GPUs and memory, same environment, not reserved for another project.
3. **The best of the free ones:** its own pool first, then units reserved for the project, then the preferred node, then
   the fewest spare GPUs.
4. **If none is free,** the step waits, and the run log names the reason.
5. **If none could ever fit,** the step fails at once with the reason.

When several steps wait, the project that used the least compute in the last 24 hours goes first, then the more urgent
priority, then the older step. With `COMPUTE_PREEMPTION` on, an urgent step can ask a less urgent one of the same
project to save a checkpoint and give up its unit.

A pool that no unit has falls back to `cpu`, unless the step named its pool. Workers started without an agent have no
unit: they read one shared stream, and the placer uses them when no unit fits.

### Environments

One worker is one Python interpreter, so an engine whose packages conflict with the rest gets its own **environment**:
`deepspeed` for DeepSpeed training and `spark` for the PySpark plugin. An environment is a Python path for process
units and an image for Docker units (`compute/environments.py`).

## 4. Leases, tokens and failures

### Why a step can be delivered twice

Redis keeps a message pending until its worker acknowledges it. The worker renews its claim every 10 s. If a claim is
idle for 30 s, another reader of the same stream may take the message. On the shared stream that is any worker. On a
unit's own stream it is that unit's next worker, and if the unit stays silent for 60 s the API sends the step to another
unit. That is what makes a crash recoverable, and it is also why a slow or cut-off worker can find that its step now
belongs to somebody else.

### The lease token

Each attempt writes a new random `lease_token` on the task record. A worker may write a result, a failure or a retry
only while the record is unfinished and still holds that token. The check and the write are one Redis transaction
(`SharedMemoryStore.write_if_owner`).

```mermaid
sequenceDiagram
  participant A as Worker A
  participant R as Redis
  participant B as Worker B
  A->>R: take the task, token = a1
  Note over A,R: A loses its connection
  Note over R: 30 s without a renewal
  B->>R: reclaim the message, token = b2
  Note over A: after 30 s without renewing, A stops its step
  A--xR: late result with token a1
  Note over R: refused, the record holds b2
  B->>R: result with token b2
  B->>R: acknowledge
```

The token protects the **record**, not the **files**. Until worker A notices, both attempts can write to the same output
path (ISS-0709).

### What happens when something fails

| Failure | Noticed by | What follows |
|---|---|---|
| The step raises an error | The worker, at once | The executor retries it by the step's retry policy, 3 times by default. Out-of-memory and CUDA errors are not retried |
| The worker process dies, its machine lives | The agent, within about 5 s | The agent restarts the worker. It reclaims its own message once the lease is 30 s old. Training resumes from its latest checkpoint; other steps start over. At most 3 times |
| A whole machine disappears | The API, after 60 s without a heartbeat | The step is placed on another unit, at most 3 times. It **starts over**, even if a checkpoint exists (ISS-0717) |
| A worker is cut off from Redis | The worker, after 30 s without a renewal | It stops its step. Any late result is refused |
| One machine of a multi-node step is lost | The worker that reclaims the rank, or the API after 60 s | The whole group is stopped and placed again |
| A step hangs while its worker is healthy | Nobody, by default | The run waits. `SHARED_MEMORY_NODE_TIMEOUT_SECONDS` sets a limit; it is off by default (ISS-0706) |
| The API process restarts | The next API process | Unfinished runs are marked `interrupted`. They do not continue. A worker may finish the step it holds, but no run receives the result |
| Redis is down | Everybody | No new steps. Workers stop their step after 30 s. Agents keep their workers running and try again. Compose turns on Redis's append-only file, so queued tasks survive a restart |

## 5. Distributed training

There are three levels. Each adds to the one before.

**One process.** The step trains in the worker, on one GPU or the CPU.

**Several processes on one machine.** Our own launcher (`core/engines/ml/training/distributed.py`) starts one process
per GPU with Python's `spawn`. It sets the variables `torchrun` would set (`RANK`, `WORLD_SIZE`, `LOCAL_RANK`,
`MASTER_ADDR`, `MASTER_PORT`), so libraries that expect `torchrun` work. It uses NCCL on GPUs and Gloo on CPUs. Only
rank 0 reports progress and returns the result. All ranks agree on pause and stop through an all-reduce, so none is left
waiting inside a collective operation.

**Several machines.** The step asks for a number of nodes. The placer waits until that many units are free on different
machines, then sends one task to each. The group is called a **gang**.

```mermaid
sequenceDiagram
  participant A as API process
  participant R as Redis
  participant W0 as Machine 1, rank 0
  participant W1 as Machine 2, rank 1
  A->>A: wait for 2 free units on 2 machines
  A->>R: one task per unit, same gang id
  W0->>R: publish my address and a free port
  W1->>R: read the address (waits up to 600 s)
  W1->>W0: connect directly, join the process group
  loop training
    W0<<->>W1: gradients (NCCL or Gloo)
  end
  W0->>R: result
  W1->>R: done
```

A rank never restarts alone. If one fails, the step fails; if one is lost with its machine, the gang is placed again.
A gang that has waited 5 minutes starts to hold free units, so that small steps cannot starve it.

### Strategies

| Strategy | What is split | Trainers |
|---|---|---|
| DDP | The data. Every GPU has the whole model | Language, Model Studio graphs, loop programs, vision-language |
| FSDP2 | Also parameters, gradients and optimizer state | The same |
| DeepSpeed ZeRO 1 or 2 | The optimizer state, and with 2 the gradients. Parameters stay whole | Vision-language only, in its own environment |

**Do not choose DeepSpeed for a graph model yet.** The run ends without an error, but the processes never exchange
gradients, so the saved model learned from only part of the data (ISS-0720). The language-model trainer refuses the
setting.

**Planned:** ZeRO 3, and DeepSpeed for the language and graph trainers.

### What several machines need

- **Direct connections between the machines.** Gradients do not go through Redis. The port is chosen at run time, so a
  firewall between the machines must allow more than one fixed port.
- **The right address.** Rank 0 publishes the address it uses to reach Redis. Behind an SSH tunnel that is `127.0.0.1`,
  which is useless to the others, so set `MW_NODE_ADDRESS` on each machine (ISS-0719).
- **A shared output folder**, reachable by every rank at the same path.

## 6. Joining machines, and security

### How a machine joins

1. An admin chooses **Compute > Register Machine** and gets a one-time token, valid for 60 minutes. The database keeps
   only its hash and a signing key derived from it, encrypted.
2. The machine starts with the token in `MW_JOIN_TOKEN` and puts the token's hash in its heartbeat.
3. The API checks the hash and answers with a signed verdict. The worker takes no step before it has a valid one.
4. The worker signs every result with the key. The token itself never leaves the machine.

The same machine may use its token again after a restart, so keep the token in its settings. With
`COMPUTE_REQUIRE_REGISTRATION=true`, the API refuses results that are not signed by a registered machine. It is **off by
default**.

### What is protected, and what is not

Redis is the trust boundary. Anyone with its password can read every task, including step settings and input paths,
delete or reorder tasks, and fake progress. With registration required they cannot forge an accepted result (ISS-0202).

- Never publish Redis or port 8000 to the internet. Use a VPN, a firewall rule or an SSH tunnel.
- API authentication is optional and off until `API_TOKENS` or `OIDC_ISSUER` is set. Compute changes are for admins.
- In Compose, only the deploy runner holds the Docker socket, which is equal to root on the host.
- Tasks are JSON, never pickled objects, so reading one cannot run code.
- A task carries the name of a secret (`secret://NAME`), not its value. The worker looks the value up in the database.
  A machine that cannot reach the platform's database therefore cannot run a step that uses a secret.

## 7. Deployment shapes

| Shape | Processes | Files | Good for |
|---|---|---|---|
| One process | The API with `local` | `var/` | Development, a laptop |
| Compose | API, coordinator, workers, Redis, object store, deploy runner, UI | Object store, and a shared `var/` | One server. Add workers with `--scale worker=N` |
| Compose with node agent | The same with `--profile agent` | The same | Workers pinned to GPUs, managed from the Compute screen |
| Server with remote workers | The server, plus `mw-worker` on each machine | The object store must be reachable by all | GPU machines elsewhere |
| Kubernetes workers | An agent that starts pods, `distributed` plugin | The object store | An existing cluster |

**Remote workers.** A remote machine needs two things from the server: Redis and the object store. It accepts no
connections itself, so it works behind NAT.

```mermaid
flowchart LR
  subgraph remote["Remote machine"]
    NA["mw-worker start<br/>agent and workers"] --> T["mw-worker tunnel<br/>local ports"]
  end
  T ==>|"SSH, outgoing only"| SSH["Server's SSH port"]
  subgraph server["Server"]
    SSH --> R[("Redis")]
    SSH --> S[("Object store")]
  end
```

Install the `modelwright-worker` package, then run `mw-worker init`, `tunnel` if Redis is not reachable directly, and
`start`. The [user guide](../USER_GUIDE.md) and [deployment guide](../DEPLOYMENT.md) have the steps. With
`ARTIFACT_STORE=local`, a step on another machine cannot find its inputs; the agent's reachability check warns about it.

A tunnel carries Redis and files. It does not carry gradients between machines (section 5).

## 8. Known limits

**By design, for now**

- **One API process.** Active runs and unit claims are in its memory. Two API processes would place steps on the same
  unit, and a restart interrupts every active run.
- **One Redis.** There is no replica or failover.
- **Upgrades are not rolling.** Workers from before the lease token ignore it, so it protects records only once every
  worker has been upgraded. Drain the workers, upgrade all of them, then start again.

**Open issues**

| Issue | Limit | Effect |
|---|---|---|
| ISS-0706 | No progress watchdog | A hung step blocks its run |
| ISS-0707 | Old heartbeats stay | Dead workers are listed for ever |
| ISS-0708 | Cancel does not check the record | It can overwrite a result written a moment before |
| ISS-0709 | The token does not cover files | Outputs of two attempts can mix |
| ISS-0710 | Queueing a task takes two writes | A crash between them loses the task |
| ISS-0711 | Liveness compares two machines' clocks | A clock one minute off makes a healthy worker look lost |
| ISS-0716 | Steps run in waves | Independent branches wait for each other |
| ISS-0717 | A step moved to another machine starts over | Training loses its progress |
| ISS-0718 | Finished tasks are never removed from Redis | Its memory grows with every step |
| ISS-0719 | Rank 0 publishes `127.0.0.1` behind a tunnel | The other ranks wait 600 s, then fail |
| ISS-0720 | DeepSpeed on a graph model is not refused | A wrong model, without an error |
| ISS-0721 | Admission reads the API machine's memory | A small server refuses steps a worker could run |
| ISS-0202 | Redis access is all or nothing | One leaked password exposes every task |

## 9. Compared with *Designing Data-Intensive Applications*

Martin Kleppmann's book names most of the ideas used here. This section says which ones the code follows, where it
differs, and which standard tools do the same job.

### Ideas the system uses

| Idea | Here | How far it goes |
|---|---|---|
| Log-based message broker | Redis streams hold the tasks | Partly. The stream is an append-only log, but consumer groups track and acknowledge single messages, as a traditional queue does. Nothing replays the log |
| At-least-once delivery | A message stays pending until acknowledged | Yes. Steps must tolerate being run again |
| Leases | A claim renewed every 10 s, lost after 30 s | Yes, judged by Redis's clock alone |
| Fencing tokens | `lease_token` on the task record | For the record, not the files. The book's tokens are increasing numbers that the storage checks. Ours are random and compared for equality, which is enough for one record but gives other storage no order to check |
| Compare-and-set | `write_if_owner`, with `WATCH` and `MULTI` | For worker writes. Cancelling does not use it yet |
| Checkpoints | Training resumes from the last one | After a worker crash or preemption, not after a move to another machine |
| Schema evolution | Task fields have defaults, so old and new versions can read each other | Reading works. Old workers ignore new rules, so the guarantees need every worker upgraded |
| Unreliable clocks | Leases avoid them | Heartbeats do not |
| Consensus | None. One Redis and one API process decide | Simple, and a single point of failure |

### Built here instead of using a standard tool

| Part | Standard tools | Why ours exists | What we give up |
|---|---|---|---|
| Task queue | Celery, Temporal | Long GPU steps with live progress, pause and resume, and a queue per GPU | Temporal's durable workflows, which survive a restart of the server |
| Pipeline executor | Airflow, Dagster | The canvas graph, artifact wiring and run controls are one model | Continuing runs after a restart, backfills, mature scheduling |
| Node agent | systemd, the kubelet | Runs without root on a lab machine, and understands GPU units and draining | The kernel-level supervision and years of hardening of both |
| Placer | The Kubernetes scheduler, Slurm | Fair share and gangs on a few machines, with no cluster to install | Topology awareness, backfilling, scale, high availability |
| Rendezvous | torchrun (torch elastic) | Redis is already there, and the placer already knows the ranks | Elastic membership: changing the number of machines during a run |
| Liveness | etcd, ZooKeeper | One dependency fewer | Agreement between several servers, and sessions that do not depend on worker clocks |

For a team that already runs Kubernetes, Slurm or Ray, using that scheduler is the better choice. The `distributed`
plugin covers Ray and Kubernetes. There is no Slurm integration.

### Gaps worth closing, in this order

1. **Refuse DeepSpeed where it does not work** (ISS-0720). It is the only item here that gives a wrong result without an
   error, and the fix is small.
2. **Keep training progress when a step moves** (ISS-0717), and **give each attempt its own output folder**
   (ISS-0709). Both are about losing or mixing results.
3. **Queue a task in one write** (ISS-0710) and **add a progress watchdog** (ISS-0706). Both leave a run waiting for
   ever.
4. **Judge liveness by Redis's clock** (ISS-0711).
5. **Trim Redis** (ISS-0718), **start steps as soon as they are ready** (ISS-0716) and **check memory where the step
   runs** (ISS-0721).
6. **Continue runs after an API restart.** The state is not stored as a log of events, so it cannot be rebuilt by
   replaying one. The stored run snapshot and the task records in Redis are a starting point.
