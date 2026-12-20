# User guide

## Settings

**Settings** (admins) shows the configuration in effect, read from `backend/.env`. Most values are changed by editing
that file and restarting the API. A few can be changed on the screen: enter a value within the range shown next to it
and press **Save**. A value out of range is refused, with the reason under the field.

| Setting | Variable | Takes effect |
|---|---|---|
| Parallel steps | `PIPELINE_WORKERS` | At once (the local worker pool is resized) |
| Upload limit (MB) | `MAX_UPLOAD_MB` | From the next upload |
| Scraper rate ceiling (requests/s) | `SCRAPER_MAX_REQUESTS_PER_SECOND` | From the next run; shared workers after they restart |

Saved values are kept in `var/config/runtime_settings.json` and override `backend/.env`; delete that file (and restart)
to go back to the `.env` values. Every change is recorded in the audit log.

## Assistant on a local model

The chat assistant answers with Claude (`ANTHROPIC_API_KEY`) or with a model you run yourself behind an
OpenAI-compatible API, such as vLLM. For a local model set, in `backend/.env` (or the shell / root `.env` for Docker
Compose, which passes them to the backend):

```
ASSISTANT_PROVIDER=openai
ASSISTANT_BASE_URL=http://localhost:8001/v1     # Compose: http://host.docker.internal:8001/v1
ASSISTANT_MODEL=<the name the server serves>    # see GET <base url>/models
ASSISTANT_API_KEY=                              # only if the server was started with --api-key
```

and restart the API. The assistant needs **tool calls**, so start vLLM with them on, for example
`vllm serve <model> --port 8001 --enable-auto-tool-choice --tool-call-parser hermes` (the parser depends on the model;
see the vLLM docs). Without them the assistant answers "The local model server cannot use tools". From Compose the
server must listen on an address the Docker network can reach (`--host 0.0.0.0` or the `docker0` address, not only
`127.0.0.1`); keep it off the public network with a firewall. Small models follow the tools less reliably than Claude:
the assistant only proposes drafts, and you still accept each step on the canvas.

## Demo data

To see every screen with data before you have your own, fill the database with the demo project:

```bash
cd backend && uv run python -m backend.seed            # about a minute on a CPU; safe to repeat
cd backend && uv run python -m backend.seed --deploy   # also deploys, monitors and rolls out (Docker, minutes)
```

It creates **Demo project** with real records: a generated shapes dataset, pipeline runs of a small classifier
(completed, one failed, one stopped with its checkpoint), the registered model with versions, card, evaluations and an
ONNX export, batch predictions, a data pipeline build, a stopped sweep, labels, team members, an invite, API tokens,
placeholder secrets and the audit events of all of it. Nothing in it runs or serves until you start it; without
`--deploy` the Deployments and Monitoring screens stay empty.

To have the API do this by itself when it starts on an empty database (no project but the default one), set
`SEED_DEMO_ON_FIRST_START=true` in `backend/.env`. It is off by default.

**Seeding the Docker Compose stack.** Run the command inside the running `backend` container; it shares `var/` and the
environment (Redis, object store, deploy runner) with the API:

```bash
docker compose exec backend python -m backend.seed            # add --deploy for the Docker deployment too
```

The seed starts its own copy of the app for the duration of the command, next to the running API. The run history
database (`var/runs.db`, SQLite) is opened by both processes; it uses WAL and a 30 s busy timeout, so they take turns
and nothing needs stopping. Leave `ORCHESTRATION_BACKEND` as the container has it (`shared_memory`): the demo's
training runs then go to the `worker` services, so keep at least one running (`docker compose up -d --scale worker=2`).
Set `-e ORCHESTRATION_BACKEND=local` only when no worker is up (the runs then train inside the seed process, in the
backend container). A seed that fails halfway removes the project and the users, invites and tokens it made, so you can
just run it again; users left by an older failed run are reused. If it stops with `503 Run history is unavailable`,
read the reason in the line `Run store unavailable, run history will not survive a restart: ...` of
`docker compose logs backend` or the seed's own output.
