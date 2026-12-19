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
