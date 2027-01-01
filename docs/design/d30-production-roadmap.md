# D30: Roadmap to large-scale production use

Purpose: what Modelwright lacks to be relied on at large scale, in the order to close it.

Status: proposal for review (2027-01-02). From the open issues and a short look at the code, not a full audit. It does
not give dates.

The order is: what can leak or lose data, then what loses work, then what limits size, then what makes the software
easier to run and extend. Each item is done when its check passes.

## P0: security and data safety

| Item | Done when | Ref |
|---|---|---|
| Backup and restore of the whole installation (database, artifacts, settings). Today: settings backups and project bundles only | a fresh machine is restored from a backup, following the deployment guide | |
| Sign-in for any installation others can reach | the deployment guide requires it, and startup warns without it | |
| Isolate custom user code in a container by default | it runs in a container also without sign-in | ISS-0196 |

## P1: long runs survive failures

| Item | Done when | Ref |
|---|---|---|
| Upload checkpoints while a step runs | a run whose machine is switched off resumes elsewhere from the last checkpoint | |
| One output folder per attempt on shared storage | two attempts of a step cannot write the same files | ISS-0727 |
| A real multi-machine training run | DDP, FSDP and DeepSpeed each finish on two machines, and one recovers from losing a machine | ISS-0472 |
| Object store reachable by remote machines, with its own credentials and encryption | a worker on another network trains on uploaded data | |
| GPU tests | the distributed tests, DeepSpeed included, run on a GPU before each release | |
| Traffic after a rollout goes to the new replicas | the candidate container is removed after promotion | ISS-0170 |

## P2: size and load

| Item | Done when | Ref |
|---|---|---|
| Streamed training data | a dataset larger than memory trains | ISS-0414, [D29](d29-one-model-contract.md) §5 |
| Postgres as the documented default for shared installations | migrations and tests run against it in CI | |
| Load tests: many users, many queued runs, large uploads | limits are measured and written down, and failures at the limit are clear | |
| Scheduling by GPU, with fair shares between users and projects. Today: priority by step type | one user's queue cannot starve another's | |

## P3: operating it

| Item | Done when | Ref |
|---|---|---|
| Metrics and tracing of the platform itself, with alerts. Deployed models are monitored already | queue length, step failures, lost workers and API errors raise alerts | |
| Versioned releases with upgrade and rollback steps. Today: no tags or releases | an installation moves between two releases and back | |
| More than one API process, with the scheduler apart | stopping one process loses no run and no request | ISS-0166 |
| A complete audit log | every action of D17 §13 is recorded | ISS-0080 |
| Dependencies with known flaws and no fixed release | each is upgraded when a fix exists, or replaced | ISS-0540, ISS-0655, ISS-0715 |
| Cloud targets checked against the real services | each deploys and answers once on a real account | ISS-0197 |

## P4: extensibility

The [D29](d29-one-model-contract.md) moves (components, one trainer, evaluator and server, the repeat step). They make
new models and data cheaper to add, and close none of P0 to P3 except streamed data, which can be built first if large
datasets are urgent.
