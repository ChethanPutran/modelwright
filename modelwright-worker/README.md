# modelwright-worker

Runs a machine as a Modelwright worker: one command sets it up, starts and stops it, and shows what it runs. The server
must use shared workers (`ORCHESTRATION_BACKEND=shared_memory`).

## Install

The package needs the server's version of the backend: both wheels are attached to every release
(`.github/workflows/publish.yml`). Download the two into one folder, then run the commands below. **Check that the
backend wheel is in that folder:** PyPI has an unrelated package that is also called `backend` (ISS-0722).

```bash
python3 -m venv mw-worker && . mw-worker/bin/activate
pip install --find-links <folder> 'modelwright-worker[gpu]'
# without a GPU, from PyTorch's index of CPU builds (PyPI's build brings CUDA):
pip install --find-links <folder> --extra-index-url https://download.pytorch.org/whl/cpu 'modelwright-worker[cpu]'
```

A worker can run every kind of step, so this installs PyTorch and the other libraries of the backend (several GB with
CUDA).

## Use

```bash
mw-worker init         # asks for the settings
mw-worker tunnel       # only when Redis is reached through SSH
mw-worker start        # checks Redis, then runs the node agent in the background
mw-worker status       # the agent, this machine's workers and their jobs; --all for every machine
mw-worker stop         # stops the agent; --workers also stops its workers after their current step
```

Get the join token from Compute > Register Machine. Keep it in the settings after the machine has joined: the worker
signs its results with a key made from it, and the same machine may use it again.

`mw-worker stop` alone leaves the workers running, so the agent can be restarted without losing a step.

## Settings

They are in `~/.modelwright/.env`, or in the folder `MW_HOME` names, readable by you only; what the worker writes goes to
`var/` beside it. Variables set in the shell win over the file. `init` can be run again: it changes only what you answer.
Without a terminal it takes the values from the environment. Secrets are never taken as arguments, which other users of
the machine could see.

| Variable | Meaning |
|---|---|
| `REDIS_URL` | The server's Redis, `redis://:password@host:port/0`; with a tunnel, its local end |
| `MW_JOIN_TOKEN` | The join token |
| `MW_TUNNEL` | `ssh` options and server for `mw-worker tunnel`, e.g. `-L 127.0.0.1:16379:<redis host>:6379 user@server` |
| `ARTIFACT_STORE`, `S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY` | The server's artifact store. Without them, steps on this machine cannot read their inputs |

Any other backend setting can be added to the file. With a tunnel, forward the object store's port too (a second `-L`).

## Develop

```bash
uv sync && uv run pytest -q && uv run mypy && uv run ruff check .
```

This environment holds the backend without its dependencies (`pyproject.toml` says why). `version` and the pin
`backend==` must equal the backend's version; a test checks it, and a release writes its own version into all of them.
