# modelwright-mlflow

A Modelwright plugin that copies **every finished run to MLflow**, for teams that compare their work there. The platform
keeps its own run history either way, and does not need MLflow.

- One MLflow experiment per project, named `modelwright/<project id>`.
- One MLflow run per pipeline run, with one nested run per step: the step's settings as parameters, its metrics, and its
  loss curves. A stopped run is marked "killed".
- Files are not copied. The paths of a step's outputs are tags of its run.

A run is copied when it ends, in the background: if MLflow is down, the run is not affected, the server's log says so, and
that run is not sent again. The project's stored secrets are masked first. MLflow's own usage reporting is turned off
unless you set `MLFLOW_DISABLE_TELEMETRY` yourself.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-mlflow      # keep the other extras you use in the same command
```

## Settings

`MLFLOW_TRACKING_URI` in `backend/.env`:

- a server, such as `http://mlflow.example.org:5000`. MLflow reads the user name, password or token of a protected server
  from the environment of the Modelwright server (`MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`,
  `MLFLOW_TRACKING_TOKEN`), not from `backend/.env`.
- a folder (the default is `mlruns` under the runtime folder), which gets an SQLite database. To look at it:

  ```bash
  cd backend && .venv/bin/mlflow ui --backend-store-uri sqlite:///$PWD/../var/mlruns/mlflow.db
  ```
