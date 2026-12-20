# Server test: GPU, containers, deployments, failure paths

Commit tested: `30f5d20` (fix(api): accept the maintainer role in the project detail contract and add the group 5 test reports (#146)), branch main, working tree clean apart from untracked `nvm_install.sh`, `opencode.json`.
Date 2026-12-20. Nothing was committed, no repo source was edited. Result key: PASS, FAIL, NOT POSSIBLE / SKIPPED (with reason).

## Known bugs found before testing (not re-investigated)
1. Concurrent Alembic migrations on an empty SQLite run store (503 "Run history is unavailable").
2. s3 artifacts: `{**outputs, **artifacts}` in `core/features/registry/service.py:154` (and `controllers/automation_platform.py:46`) makes the registry refuse a run's model. Affected my tests: `POST /models` with a compose-stack model path answered `400 ... is not a model written by a run of this project`, so I could not create a registry model of my own in the compose stack (see D-6). With `ARTIFACT_STORE=local` (Part A) the seed registered 4 models fine.
3. Seed cleanup leaves demo users. 4. One-off seed container does not exit. 5. nginx keeps a stale backend IP (restart frontend). I did not restart backend/frontend; the UI proxy answered 200 at the end.

## 0. Environment
| Item | Result |
|---|---|
| GPUs | 4x NVIDIA RTX A6000, 48 GB each, driver 580.196.07, CUDA 13.0 (driver). Shared server: GPU0 and GPU3 hold about 42 GB for other users, GPU1 and GPU2 were at 100 % utilisation from other processes (about 3 GB used). I only used GPU1 (and 2 visible) |
| Docker | runtimes `runc io.containerd.runc.v2 nvidia`, default `runc`; `nvidia-ctk` and `nvidia-container-runtime` installed |
| Disk / memory | /data2 2.2 TB free; 251 GB RAM, 155 GB available |
| Usable GPU | yes, so Parts A and C ran |

## A. GPU without Docker
Setup: venv NOT created in `backend/` (none existed there, but I did not want to change what the user might use); I used `UV_PROJECT_ENVIRONMENT=/data2/chethan/mw-test-scratch/venv uv sync --extra cu` (torch 2.14.0+cu130). Backend `uvicorn` on 127.0.0.1:8001, `ORCHESTRATION_BACKEND=local`, `ARTIFACT_STORE=local`, `RUNTIME_PATH` in the scratch folder, `RUN_STORE_URL` empty, `CUDA_VISIBLE_DEVICES=1,2`. Note: local mode still needs Redis (a `6399` URL failed with `The build did not start: Error 111 connecting to 127.0.0.1:6399`, seed aborted); I used the compose Redis container's bridge IP, private db 14 (empty before, flushed after). Port 8001 is also bound on `10.24.36.121` by someone else's docker-proxy; my 127.0.0.1 binding coexisted. The demo seed (`python -m backend.seed`, no `--deploy`) ran once, successfully, against this runtime (so bug 2 is only with s3).

| Case | Result | Evidence |
|---|---|---|
| A1 torch CUDA | PASS | `2.14.0+cu130 13.0 True 4` (device count 4; free memory per GPU listed) |
| A2 training uses the GPU | PASS | seeded runs recorded `device: cuda`, `gpu_name: NVIDIA RTX A6000`, `gpu_count: 2`; during a 100-epoch run `nvidia-smi --query-compute-apps` showed the backend pid on GPU-99b53d7f (index 1) with 370 MiB, utilisation 100 % (shared with another user); run `completed` |
| A3 Compute / system endpoints | PASS with defects | `GET /system/info` `cuda_available true, cuda_version 13.0`; `/system/metrics` `gpu.devices[]` with `memory_used_gb`, `memory_free_gb`, `utilization_percent`, `temperature_c` per GPU; `/system/resources` `free_memory_gb [5.39,44.53,44.52,6.15]`. Defects: B-GPU-3, B-GPU-4 |
| A4 run that fits passes | PASS | model widened to 9000 channels (about 33 GB): training and evaluation completed |
| A5 run that does not fit fails readably, not a hang | FAIL | 12000, 13000, 16384 channels: step fails, not a hang, but the user sees `CUDA error: an illegal memory access was encountered ... Sticky error detected / Returning 700 (CUDA_ERROR_ILLEGAL_ADDRESS)`. The log shows attempt 1 was a clean `CUDA out of memory. Tried to allocate 4.83 GiB. GPU 0 has a total capacity of 47.40 GiB of which 1.35 GiB is free.` but the retry handler retried in the same process (`Attempt 1 failed` ... `Attempt 2 failed`) and the last error replaced the OOM. B-GPU-1 |
| A6 next run after the OOM | FAIL | the API process kept 44212 MiB on the GPU and the small run that passed before now failed with the same illegal memory access; only a backend restart cleared it (confirmed 3 times). B-GPU-2 |
| A7 several GPUs: which GPU a step gets | NOTE / FAIL | there is no per-step GPU assignment; no code sets a device or `CUDA_VISIBLE_DEVICES` for a step. Two concurrent runs both trained in one process on the first visible GPU (index 1, 402 MiB total) while the second visible GPU (index 2) stayed unused. Nothing checks GPU free memory before admitting a step (the scheduler reserves host RAM only), so two big runs collide with OOM. B-GPU-5 |
| A8 cleanup | PASS | backend stopped, Redis db 14 flushed (36 keys to 0), scratch folder (venv, runtime, logs) removed, no process left on the GPU |

## B. Containers and deployments (compose stack)
Stack: backend, coordinator, deploy-runner, frontend, object-store, redis, 2 workers, all Up. Header `X-Project-Id: p_87475a13be47`. I deployed my own copies of model `shapes-classifier` (v5 and v4 folders) for destructive cases. Seeded deployment `9ecd9d99-...` still exists, healthy, same container and port.

| Case | Result | Evidence |
|---|---|---|
| D-1 deploy | PASS | `POST /deployment/add` (`config.model_path`, `host_port` 47811) -> healthy in under 45 s; container `llm-model-1e774a8bb89f-0`, `127.0.0.1:47811` |
| D-2 /health /info /predict | PASS | `{"status":"ok",...}`; `/info` classes circle, square; `/predict` -> `{"predictions":[{"label":"square","score":0.897425,...}]}` |
| D-3 Try-it proxy | PASS | `POST /deployments/{id}/predict {"route":"/predict","body":{"images":[...]}}` -> `{"status_code":200,...}` for my deployment AND for the seeded one (so the proxy works, it goes through the deploy runner). Route `/../etc/passwd` -> 400 `Route ... is not a model server route (/predict, /generate, /fill-mask, /info, /health)` |
| D-3b backend cannot reach `localhost:PORT` | FAIL (confirms the coordinator note) | from the backend container `http://localhost:32904/health` and `http://localhost:47811/health` -> `Connection refused`; `deploy-runner` resolves to 192.168.193.3 and `DEPLOY_RUNNER_URL` is set, so the earlier "name resolution fails" only happens while the deploy-runner container is stopped (see D-9). Anything that calls the stored `endpoint` directly from the backend (the seed's 70 requests) fails; anything via the runner works. Suggested fix: store/serve through the runner or the model network name, or have the seed use the proxy |
| D-4 metrics page | PASS | 73 requests after 70 predictions + 1 bad input, `latency p95 5 ms`, `peak 73 per minute`; seeded deployment: `requests 1` after my single proxy request |
| D-5 drift | PASS (alert list empty) | 70 dark images: tile `inputs_drifting 4 of 6 critical`; brightness psi 7.55, contrast 8.25, predicted class 0.87, input vectors mmd 1.41, all `critical`. `GET /alerts` stayed `{"items":[]}` and `banner` was `null` after 90 s, so no alert fired within that time (alert rules need the condition to hold longer). The 400 for a bad image was not counted in `error_rate` (0.0 %). B-DEP-6 |
| R-1 canary: pause, resume, promote x3 | PASS | status `paused`, `running`, stages 10 -> 25 -> 50 -> 100, `completed`; bad action -> 422 `Input should be 'pause', 'resume', 'promote' or 'rollback'` |
| R-2 A/B and blue-green with pause, resume, rollback | PASS | rollback -> `rolled_back`, candidate container removed; promote after rollback -> `The rollout is rolled back; it can no longer change` |
| R-3 blue-green promote | PASS (rollout), FAIL (versions) | `completed`. After the canary and the blue-green completed, `GET /deployments/{id}` still says `model_version 5` (expected 6, then 4), `model_uri` unchanged, the old container `-0` is still the serving one, and the candidate containers `-v6`, `-v4` and their images keep running. The registry flipped production to 6, then 4, so the registry and the deployment disagree (the seeded model's production stage changed from v5 to v4: I restored v5 production, v6 staging, v4 staging; originals of v1-v4 other than 5/6 are approximate). B-DEP-2 (known as ISS-0263) |
| R-4 candidate = deployed version | PASS | 400 `v5 is already the deployed version` |
| D-6 409 on a deployed version | NOT POSSIBLE | to see it go away I would have to delete a seeded registry version (the auto mode check refused my first attempt, correctly) and I cannot create a registry model of my own (known bug 2). Needs owner approval. Not marked passed |
| D-7 remove with `remove_image=true` | PASS (with leak) | `DELETE /deployment/containers/{id}?remove_image=true` -> `{"removed_containers":["llm-model-266e2f52a5ae-0","llm-model-266e2f52a5ae-1"]}`; the `:latest` image is gone. For the deployment that had rollouts, the candidate images `model-1e774a8bb89f:v4` and `:v6` stayed (I removed them by hand). B-DEP-3 |
| D-8 remove twice | PASS | second call `{"removed_containers":[]}` 200; `DELETE /deployments/{id}` twice -> 200 `deleted:true` both times; unknown id -> 404 `Deployment doesnotexist not found` |
| D-8b row after delete | FAIL | after `DELETE /deployments/{id}` (`deleted:true`) the row still lists as `stopped`/`failed` (5 rows remain). Known ISS-0262, still present. B-DEP-4 |
| D-9 port clash | PASS with leaks | second deployment on 47821 -> job `failed`: `500 Server Error ... failed to set up container networking: ... Bind for 127.0.0.1:47821 failed: port is already allocated` (raw Docker text, no friendly message); a container `llm-model-bf71d6d7ed42-0` stays in state `Created` until removed. B-DEP-5 |
| D-10 bad model path | PASS | `/app/var/models/nope/zzz` -> `Deploy runner refused POST /deploy (422): {"detail":"Model must be an existing folder under /app/var"}`; `/etc` -> deployment row `failed` but `GET /deployment/status/{job}` stays `pending` (ISS-0261) |
| D-11 replicas on a fixed port | PASS | `replicas 2, host_port 47821` -> ports 47821 and 47822, both healthy, `replicas_ready 2/2` |
| D-12 restart | PASS | `POST .../restart` 202 (containers recreated, both healthy 40 s later) |
| D-13 "upgrade" | PASS / NOTE | `POST .../routing-token` recreates the replicas (same version); the version upgrade is done through a rollout (R-1..R-3), which has the stale-version defect |
| D-14 deploy runner stopped (`docker compose stop deploy-runner`) | PASS | list and detail still answer 200 (detail shows status `unknown`); `GET /containers`, restart, routing-token -> 503 `Deploy runner at http://deploy-runner:8100 is not reachable: [Errno -3] Temporary failure in name resolution`; a new deployment fails with the same text. Runner started again, `/containers` answers. Message is clear but shows a DNS error, not "stopped" |
| D-15 `/containers` project filter | FAIL | with `X-Project-Id` of the Demo project `GET /deployment/containers` returns `{"containers":[]}` while the seeded container is running; without the header it lists it. The seeded deployment's job record is in the Default project while `/deployments` lists it under Demo. B-DEP-7 |
| D-16 `GET /deployment/jobs` | FAIL | once a deployment job exists: `500 {"error":"Internal server error","message":"1 validation error for ListJobsResponse\njobs.0.execution_id\n  Input should be a valid string [type=string_type, input_value=UUID('91b17164-...'), input_type=UUID]"}`. B-DEP-1 |
| W-1 pause, resume | PASS | 100-epoch run (own saved pipeline): `paused` control, epoch frozen at 21 for 20 s, resume -> epoch 32 ten seconds later |
| W-2 stop | PASS | `{"action":"stop","applied":true}` -> status `cancelled`, training step `cancelled` at epoch 23; stop on a finished run -> `applied:false` |
| W-3 pause/resume of a finished run | PASS | 409-style messages `Execution is completed; nothing to pause` |
| W-4 `docker compose kill worker` mid-step | PASS (slow) | killed both workers at training epoch 40; for 100 s the run stayed `running`, epoch 40, no error (no worker to notice); after `docker compose up -d --scale worker=2` the step restarted from the beginning (epoch 22 after 25 s, not 40+), finished all 100 epochs and the run `completed`. No checkpoint resume. The run does not show that it lost a worker. B-WRK-1 |
| W-5 rerun | NOT POSSIBLE | no route: `POST /executions/{id}/rerun` -> 422 `Input should be 'pause', 'resume' or 'stop'` (RerunRequest is a planned contract only). Re-running the saved pipeline by `pipeline_id` works and I used it |
| W-6 delete a finished run | FAIL | `DELETE /pipelines/executions/{id}` on a completed run -> 200 `{"status":"cancelled","message":"Execution cancelled successfully"}` and the run is still there (`GET` 200, status `completed`). Same for a cancelled run. There is no way to delete a run record. B-WRK-2 |
| UI proxy | PASS | `127.0.0.1:3000/` 200 and `/api/v1/deployment/deployments` through nginx 200. I did not drive the UI pages with a browser |

## C. GPU inside containers (report only)
Override file written outside the repo (scratch, since removed; copy kept in the agent scratchpad `keep/docker-compose.gpu.yml`): `services.worker.deploy.resources.reservations.devices: [{driver: nvidia, device_ids: ["1"], capabilities: [gpu]}]`. Used as `docker compose -f docker-compose.yml -f <file> --project-directory . up -d --no-deps --scale worker=2 worker`, then restored with the plain `up -d --no-deps --scale worker=2 worker`.

| Case | Result | Evidence |
|---|---|---|
| C1 worker gets the GPU | PASS | `nvidia-smi -L` inside the worker: `GPU 0: NVIDIA RTX A6000 (UUID: GPU-99b53d7f-...)` (device 1 of the host). The nvidia runtime and toolkit work with compose |
| C2 worker can use it | FAIL as built | the worker image is the CPU build: `torch 2.14.0+cpu, cuda None, torch.cuda.is_available() False`. Needs `TORCH_EXTRA=cu` (rebuild of the worker image, several GB). I did NOT rebuild: it would replace the image the other session's stack uses. Not run |
| C3 deployed model server on GPU today | NO | the deploy runner starts model containers without `device_requests`/runtime (no `DeviceRequest` or `nvidia` anywhere in `backend/src`), and the model image has torch `2.14.0+cpu`, `cuda.is_available() False`, also with `docker run --gpus device=1` (`2.14.0+cpu False`). A deployed model server runs on CPU only |
| restored | PASS | workers recreated without GPU request (`DeviceRequests null`), stack Up |

## Bugs found, with suggested fixes
- **B-GPU-1** An out-of-memory error is retried in the same process and the user sees `CUDA error: an illegal memory access` instead of `CUDA out of memory. Tried to allocate 4.83 GiB ...`. Fix: do not retry `torch.OutOfMemoryError` / CUDA errors in `retry_handler`; `torch.cuda.empty_cache()` and keep the first message; add a hint (lower batch size or model size).
- **B-GPU-2** After a CUDA failure the process stays holding the memory (44 GB) and every later GPU step fails until restart (local mode; workers in shared_memory mode would be hit the same way). Fix: run each GPU step in a subprocess, or exit the worker after a CUDA error so it restarts clean.
- **B-GPU-3** `/system/resources` and `/system/metrics` list all 4 GPUs (NVML) while `/system/info` says `gpu_count 2` (torch with `CUDA_VISIBLE_DEVICES=1,2`); the Compute screen shows devices the platform cannot use. Fix: narrow NVML devices by `CUDA_VISIBLE_DEVICES` like `metering.py` does.
- **B-GPU-4** Per-step `gpu_memory_gb` is the sum over all GPUs and all processes (91.7 GB for a 0.4 GB job). Fix: use `nvmlDeviceGetComputeRunningProcesses` for the step's process.
- **B-GPU-5** No GPU scheduling: no device assignment per step, no GPU memory in the scheduler's admission check. Fix: a GPU pool in the scheduler (free memory from NVML, `CUDA_VISIBLE_DEVICES` per step) and a pre-flight check against `W-MEM-101` (today only a warning).
- **B-DEP-1** `GET /deployment/jobs` returns 500 once a job exists (UUID into a `str` field). Fix: `str(execution_id)` or type the field as `UUID | str`.
- **B-DEP-2** (ISS-0263) A completed rollout leaves the deployment on the old version/uri/container and leaves candidate containers and images behind. Fix: on completion swap the baseline replicas to the candidate, update `model_uri` and version, remove the old containers and candidate-tagged images.
- **B-DEP-3** `remove_image=true` removes only `:latest`; `:vN` candidate images stay. Fix: remove every `llm-platform/model-<short>:*` tag.
- **B-DEP-4** (ISS-0262) `DELETE /deployments/{id}` returns `deleted:true` but the row stays. Fix: delete the deployment record.
- **B-DEP-5** Port clash shows the raw Docker error and leaves a `Created` container. Fix: check the port before `containers.run`, and remove the container when start fails.
- **B-DEP-6** Drift is `critical` but no alert and no banner appears within 90 s; bad requests (400) are not in `error_rate`. Fix: say in the UI how long a rule must hold, and count 4xx separately.
- **B-DEP-7** `/deployment/containers` filters by the job record's project, which differs from the project of the deployments list for the seeded deployment (empty list in the Demo project). Fix: use the same project source as `/deployments`; also have the seed record the project on the job.
- **B-DEP-8** Backend cannot call the stored endpoint `http://localhost:<port>` (it is the backend container). Fix: see D-3b.
- **B-WRK-1** After the workers die the run stays `running` with no signal; the step is restarted from epoch 0 once a worker returns. Fix: show "waiting for a worker" and resume from the last checkpoint.
- **B-WRK-2** `DELETE /pipelines/executions/{id}` only cancels; a finished run cannot be deleted and the answer says "cancelled". Fix: delete the record for finished runs or document and rename the route.
- Contract gaps: `POST /executions/{id}/rerun` is not implemented (W-5).

## Left behind / needs owner approval
- Nothing running from my tests: no extra containers, no `llm-platform/model-1e774a8bb89f|266e2f52a5ae` images, scratch folder and Redis db 14 removed. Seeded deployment `9ecd9d99-...` untouched and healthy.
- Rows I could not remove (API has no working delete): deployment rows `266e2f52` (stopped), `1e774a8b` (stopped), `29177a7c`, `160d15b7`, `bf71d6d7`, `9c7bc1df` (failed; the last was deleted) in the Demo project, and the run-history entries of these deployments and of my pipeline runs (runs 12 to about 25). Removing them needs owner approval (rows live in `var/runs.db`).
- The seeded `shapes-classifier` stages were changed by my rollouts and restored by hand (v5 production, v6 staging, v4 staging); v1 to v4 stages may differ from the original seed.
- The D-6 409 check needs a deletable registry version (owner approval or fix of bug 2).
- `var/runs.db.bak*` untouched.
