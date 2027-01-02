# Storage and database

Modelwright keeps records in a database and everything large in files. To move or back up an installation you need both, and
the key that opens the secrets.

## In short

- **One folder holds all runtime files:** `var/` in the source folder, `/app/var` in Docker. `RUNTIME_PATH` moves it.
- **One database holds the records:** SQLite in that folder by default, or Postgres.
- **Object storage is for steps that run on other machines.** It carries their inputs and outputs.
- **Redis holds only work in progress.** It is needed for workers, not for history.
- **The schema updates itself** when the server starts.

```mermaid
flowchart TB
  API["API process"] --> DB[("Database<br/>SQLite or Postgres<br/>65 tables")]
  API --> V[("Runtime folder<br/>datasets, models, graphs,<br/>recipes, logs")]
  API <--> R[("Redis<br/>tasks and signals")]
  W["Workers on<br/>other machines"] <--> R
  W <--> S[("Artifact store<br/>S3, Google, Azure")]
  API <--> S
  W -.->|"only for secrets"| DB
```

## What is kept where

| Thing | Database | Files |
|---|---|---|
| Runs, steps, metrics, logs, lineage | Yes | The outputs themselves |
| Pipelines, data pipelines and generators, with revisions | Yes | |
| Users, roles, tokens, projects, audit log | Yes | |
| Secrets | Encrypted | The master key, unless you set it |
| Registered models and versions | Yes | The model folders |
| Sweeps, experiments, labels, alerts, rollouts, comments | Yes | |
| Datasets | | `data/uploads/`, each with a `meta.json` |
| Model graphs and custom components | | `models/graphs/`, `models/components/` |
| Recipes | | `models/recipes/` |
| Settings changed on the screen | | `config/` |

## The runtime folder

| Folder | Holds | Safe to delete? |
|---|---|---|
| `runs.db` | The database, when it is SQLite | No |
| `data/uploads/` | Datasets and their versions | No |
| `data/raw`, `processed`, `featurized` | Outputs of data steps | Only if no run or retry needs them |
| `data/evaluations`, `data/predictions` | Reports and batch predictions | No, if you want to keep them |
| `models/` | Trained models, graphs, recipes, checkpoints | No |
| `keys/` | The master key of the secrets | Never. Without it, stored secrets cannot be read |
| `config/` | Saved settings and their backups | No |
| `plugin_packages/`, `plugins/` | Plugins installed from the screen, and which are enabled | You would have to install them again |
| `bundles/` | Exported and uploaded project bundles | Yes, when you no longer need them |
| `cache/`, `temp/` | Downloads and working files | Yes, while nothing runs |
| `logs/` | The server's log | Yes |

## The artifact store

| `ARTIFACT_STORE` | Use it when |
|---|---|
| `local` (default) | All steps run on this machine, or every machine mounts the same folder |
| `s3` | Workers have their own disks. Also works with S3-compatible servers; Compose includes one |
| `gcs`, `azure` | You are on those clouds |

A finished step's files are uploaded first and a list of them, with sizes and checksums, last. A folder without that list
is incomplete and is never read. A worker downloads only what it does not have, and checks it.

## The database

`RUN_STORE_URL` chooses Postgres. Changes of the schema are numbered scripts that run when the server starts, and a lock
makes sure that only one process runs them. SQLite uses write-ahead logging and waits up to 30 seconds for a lock. Move to
Postgres when several people work at once.

| Group | Examples of tables |
|---|---|
| Runs | `pipeline_runs`, `pipeline_steps`, `step_metrics`, `step_logs`, `run_artifacts`, `lineage_edges` |
| Definitions | `pipeline_definitions`, `pipeline_definition_revisions` |
| People and projects | `users`, `api_tokens`, `projects`, `project_members`, `invites`, `audit_events` |
| Models in use | `registered_models`, `model_versions`, `deployment_metric_buckets`, `drift_scores`, `rollouts` |
| Training | `sweeps`, `sweep_trials`, `experiments`, `experiment_runs` |
| Machines | `compute_nodes`, `compute_units`, `machine_registrations`, `machine_samples` |

## Backing up

1. Stop the server and the workers. A SQLite file that is copied while the server writes to it can be broken.
2. Copy the database: the file `runs.db` together with its `-wal` and `-shm` files, or a Postgres dump.
3. Copy `data/uploads`, `data/evaluations`, `data/predictions`, `models`, `config` and `keys` from the runtime folder.
4. Keep `backend/.env` somewhere safe and separate, above all `SECRETS_KEY`.

**Settings, Backups** saves the settings only. A **bundle** moves one project's graphs, datasets, run records, comments and
notes, and is not a full backup.

## Where the code is

| Part | Code |
|---|---|
| Paths and settings | `core/platform/config.py` |
| Artifact store and checksums | `core/platform/storage/` |
| Schema scripts | `core/platform/database/migrations/versions/` |
| Runs and lineage | `core/pipeline/engine/run_store.py` |
| Design | [D16](../design/d16-storage-and-experiments.md) |

## Limits

- Model graphs, recipes and uploaded datasets are files on the API's machine. With an object store, what a step takes as
  input is copied there when the step goes to a shared worker.
- Redis keeps the record of a finished task for 7 days. Records written before 2027-01-01 have no expiry and stay.
