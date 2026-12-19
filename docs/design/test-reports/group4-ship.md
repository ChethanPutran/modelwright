# Group 4 (Ship) end-to-end test report

Date 2026-12-20. Branch `test/e2e-group4`. Stack: backend on :8033 (`ORCHESTRATION_BACKEND=local`, throwaway `RUNTIME_PATH`, own SQLite run store, Redis db 9), `vite preview` on :3133, demo project seeded with `python -m backend.seed`, real Docker daemon (every container and image created was removed afterwards). Driven through direct API calls and headless Chrome (Playwright).

Result key: PASS, FAIL (with ISS), NOTE (works, observation). Cases not run are listed at the end.

## Registry: models, versions, cards, export

| Case | Steps | Expected | Result |
|---|---|---|---|
| M-1 register model | `POST /models` name `tiny-cpu`, task, `model_uri` of a run's model | 201, v1 | PASS |
| M-2 duplicate name | same name again | 409 | PASS |
| M-3 bad name, bad task | `Bad Name!`, task `nonsense` | 400 with reason | PASS |
| M-4 add version, bad uri | `/etc/passwd`, `/tmp/nonexistent`, unknown model | 400, 400, 404 | PASS |
| M-5 add version | valid uri, stage staging | 201 v2 | PASS |
| M-6 promote / describe / bad stage | PATCH stage production, description; bad stage; missing version | 200, 200, 422, 404 | PASS |
| M-7 card edit | PUT card sections, GET back, bad body, missing version | saved with `updated_by`; 422; 404 | PASS |
| M-8 card PDF | GET `card.pdf` | `application/pdf`, `%PDF-` | PASS |
| M-9 export formats | list formats | ONNX and int8 supported, others coming soon / not applicable | PASS |
| M-10 export ONNX | `POST .../exports` (`options: {}`) | 202, job completes, artifact written | PASS (the contract EXAMPLE with ONNX options is rejected, ISS-0269) |
| M-11 export refused | tensorrt, unknown format, huggingface on a graph model | 400 with reason | PASS |
| M-12 delete version / model | delete v2, again, delete model, GET | 204, 404, 204, 404 | PASS |
| M-13 delete deployed version / model | delete the version a live deployment serves | 409 | PASS |
| M-UI-1 Models screen | Register (invalid name shows the server error; valid name registers), Promote to production, Add version, Delete version / model (confirm dialog, 409 shown as an alert) | works | PASS (picker lists duplicates, ISS-0268) |
| M-UI-2 Export screen | formats listed, coming-soon disabled, ONNX Export starts a job | works | PASS |
| M-UI-3 Card screen | Edit, Save, Export PDF download, Share copies the link | works | PASS |

## Deployments (local Docker)

| Case | Steps | Expected | Result |
|---|---|---|---|
| D-1 deploy | `POST /deployment/add` with a trained model, wait | container healthy, listed, endpoint | PASS |
| D-2 health, info, predict | curl the container; `POST .../predict` proxy; `/../etc` route | 200 prediction; proxy 200; path refused 400 | PASS |
| D-3 API key | deploy with `require_api_key` | no key 401, `/health` 200, Try-it proxy 200 | PASS |
| D-4 two replicas on fixed port | `host_port` 47777, `replicas` 2 | ports 47777 and 47778 | PASS |
| D-5 restart | `POST .../restart` | 202, containers recreated, healthy | PASS |
| D-6 upgrade | `POST .../routing-token` (UI Upgrade) | replicas recreated one at a time, API key still enforced | PASS |
| D-7 try-it UI | upload image, Send Request | prediction shown | PASS |
| D-8 delete | `DELETE /deployment/deployments/{id}` | containers removed, row gone | FAIL: row stays `Stopped`, see ISS-0262 |
| D-9 delete twice / unknown | repeat; unknown id | 404 | FAIL: repeat answers 200 `Removed 0 containers` (ISS-0262); unknown id 404 PASS |
| D-FAIL-1 port clash | `host_port` held by another process | clear failure | PASS: `Port 47777 is already in use` on the job; the screen shows no reason (ISS-0265) |
| D-FAIL-2 model path missing / outside `INPUT_PATH_ROOTS` / empty | `/tmp/nope/zzz`, `/etc`, `""` | job failed with reason | PASS for the run (failed after 3 retries); `/status` stays `pending` (ISS-0261) |
| D-FAIL-3 `/etc` detail | open the failed deployment | 200 | FAIL (500) before the fix, fixed (ISS-0260) |
| D-FAIL-4 not a saved model (bad image input) | empty model folder | `... is not a saved model` | PASS |
| D-FAIL-5 no Docker daemon | backend restarted with `DOCKER_HOST` pointing nowhere | list works, containers/restart/delete/upgrade 503 with `Docker is not reachable`, new deployment fails with the same text | PASS |
| D-FAIL-6 validation | `replicas` 99 | 422 | PASS |
| D-UI-1 list and detail | Deployments screen, remove a failed row | row dismissed | FAIL (ISS-0262, ISS-0265) |

## Monitoring and drift

| Case | Steps | Expected | Result |
|---|---|---|---|
| MO-1 traffic tiles | 80 predictions plus one 400, wait for the collector (60 s) | requests 84, error rate, p95 | PASS |
| MO-2 drift | dark-background images against a bright training set | PSI/MMD critical for brightness, contrast, input vectors | PASS |
| MO-3 alert rules | GET defaults, PUT edit, bad metric, negative threshold, empty list resets | 200, 200, 422, 400, defaults back | PASS |
| MO-4 windows, unknown deployment | 1h/24h/7d/30d, `9y`, unknown id | 200, 422, 404 | PASS |
| MO-UI-1 | window buttons, Alert Rules dialog edit/save/reopen (persisted), negative value error | works | PASS |
| MO-5 alerts list | `/alerts?status=open` | page | PASS (empty: no rule held long enough; no acknowledge/resolve route) |

## Rollouts

| Case | Steps | Expected | Result |
|---|---|---|---|
| RO-1 validation | candidate 99, candidate = deployed, second while one is active | 400, 400, 409 | PASS |
| RO-2 canary, pause, resume, bad action | | 200, 200, 422 | PASS |
| RO-3 canary to completion | promote through stages | `completed`, registry production = candidate | FAIL (stale version on the deployment, ISS-0263) |
| RO-4 A/B and blue-green with rollback | start, rollback, promote after rollback | candidate removed, 409 on later change | PASS |
| RO-5 delete deployment during a rollout | | containers (incl. candidate) removed, rollout ends | FAIL: rollout stays `running` (ISS-0262) |
| RO-UI-1 | Start Rollout, Pause, Resume, Roll Back (confirm) | works | PASS (stale stage label, ISS-0269) |

## Batch inference

| Case | Steps | Expected | Result |
|---|---|---|---|
| B-1 run over a dataset | `max_rows` 40, batch 8 | completed, summary, predictions, histogram, low-confidence filter | PASS |
| B-2 list, unknown job | | 200, 404 | PASS |
| B-3 failures | dataset missing, empty model folder, no inputs | failed with reason (raw tokenizer error for the empty folder) | PASS, `/status` unreliable (ISS-0261) |
| B-4 validation | `batch_size` 0 | 422 | PASS |
| B-5 project scope | list with another project | empty | PASS |
| B-UI-1 | New batch job dialog (typed paths), Start, completes; Download Predictions, Open in Artifacts buttons present | works | PASS (no suggestions in the pickers, ISS-0264) |
| B-CRUD | delete / stop a batch job | | NOTE: no delete route or button (ISS-0266) |

## Roles (API tokens, default project)

Viewer: every write route above answered 403 (models, cards, exports, deploy, restart, predict proxy, alert rules, rollouts, delete). Developer: models, cards, exports and batch inference allowed; deploy, restart, rollouts, alert rules, delete deployment 403. Maintainer: all allowed. PASS. (Personal tokens made by the bootstrap admin belong to a separate user, who is not a member of the demo project; membership checks answered `not a member` as designed.)

## Concurrency

Model card PUT and alert-rules PUT are full replacements with no version check: the last writer wins and `updated_by` records who. Not a failure, recorded as design (NOTE). A real two-browser edit test was not run.

## Fixed in this branch

ISS-0260 (`folder_size` raising on an unreadable folder, giving a 500 on the deployment detail), test `backend/tests/storage/test_sizes.py`.

## Not tested

Kubernetes and cloud targets; Docker image build failure for a bad Dockerfile (no way to pass one); stopping a batch job mid-run (the job finished in seconds); deleting a registry version while a rollout runs; real multi-user editing; notifications for deployment health (the bell showed unread items, content not checked).
