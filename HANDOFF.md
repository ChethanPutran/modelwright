# Modelwright handoff (2027-01-01)

Written at the end of a session on the 7 GB laptop, which cannot run the full backend suite (the kernel killed pytest
workers for lack of memory). Continue on a bigger machine. Check every item against `git log origin/main`, `git status`
and `gh pr list` before acting on it.

## 1. Where things stand

- **main** is at `d6c3c00a` (#527). `origin/main` was the same when this was written.
- **Branch `fix/task-fencing`** (from main, committed and pushed to `origin`, no PR yet): lease tokens for
  shared-memory tasks (ISS-0705) and giving up lost ranks of multi-node steps (ISS-0712). Details in §2.1.
- **Branch `feat/worker-package`** (from main): no commits. Its only change, moving `pytest` and `pytest-asyncio` from
  the backend's dependencies to the `dev` group, is in `git stash` on the laptop (`stash@{0}`) and in
  `worker-package-stash.patch`. Details in §2.2.
- `stash@{1}` (`docs/issue-tracker-audit`) is older and unrelated; leave it.

### 1.1 Getting the work on the new machine

```bash
git fetch && git switch fix/task-fencing          # tracks origin/fix/task-fencing
# later, for the packaging work (the stash is only on the laptop; the patch is in the handoff folder,
# ~/Desktop/Chethan/aiml_projects/advanced_projects/personal_ai/modelwright-handoff/ on the laptop):
git switch -c feat/worker-package origin/main && git apply /path/to/worker-package-stash.patch
```

## 2. Next work, in the user's order

### 2.1 Finish `fix/task-fencing` (ISS-0705, ISS-0712)

**Why:** a worker that could not reach Redis for longer than its lease (30 s, e.g. a dropped SSH tunnel) kept running
its step while another worker reclaimed it; both wrote the same outputs, and the late worker overwrote the task record
(even `cancelled`), acknowledged a message it no longer held and could schedule a retry.

**What changed** (all in `backend/src/backend/core/pipeline/engine/orchestration/`):
- `models.py`: `OrchestrationTask.lease_token` (new per attempt; cleared by `schedule_retry`); `TERMINAL_STATES` moved
  here (worker imports it; `pipeline_bridge.py` still has its own copy, left alone).
- `shared_memory.py`: `write_if_owner(task, expected_token) -> bool`, a WATCH/MULTI transaction that writes only while
  the stored record is unfinished and holds `expected_token` (missing record = untaken). `schedule_retry` now returns
  bool and writes through it.
- `worker.py`: takes a task on with a new token (checked against the token it read, so two reclaimers cannot both take
  it); writes results, failures, retries and crash give-ups only through `write_if_owner`; on a refused write it drops
  its outcome and does **not** acknowledge the message (it belongs to the new holder). `_keep_lease` checks the record
  *before* renewing (renewing with XCLAIM would steal the message back) and stops the step when the record holds another
  token or renewals failed for a whole lease period. A worker that stopped this way reclaims its own message after the
  lease and takes the task on again (crash resume).
- `gang.py`, `worker.py`, `pipeline_bridge.py` (ISS-0712): a reclaimed task of a multi-node step is failed at once
  with `gang.RANK_LOST_ERROR` instead of being resumed alone; `_wait_gang` reads that error as a lost unit and places
  the whole gang again.
- Docs: `docs/design/d14-distributed-orchestration.md` (lease tokens), orchestration `README.md`, regenerated module
  facts (`scripts/module_readmes.py`), `docs/design/ISSUES.md` rows ISS-0705 to ISS-0712.

**Tests:** `backend/tests/shared_memory/test_task_fencing.py` (7, real Redis db 15): all fail without the source change
and pass with it. Plus `test_crash_resume.py` (FakeStore now returns copies, like Redis, and has `write_if_owner`; new
gang test) and `test_gang.py` (new `rank-lost` outcome and test).

**Verified on the laptop:** ruff ratchet clean; mypy on the changed files shows the same 6 errors as main (the
`lint_ratchet.py mypy` run segfaulted, exit -11, probably memory: **rerun it**); `tests/shared_memory` plus the compute,
machine and data-jobs API tests: 174 passed, 1 failed:
`tests/api/test_compute_nodes_api.py::test_the_reachability_check_reports_redis_the_store_and_shared_data` failed
under load and **passed alone** with the change (38 s), so it looks timing-sensitive, not broken. **The full suite has
not completed** (OOM). To do:
1. `cd backend && .venv/bin/python -m pytest tests -q -n 4 --dist loadfile` (needs a local Redis for db 15), the lint
   ratchets (`ruff`, `mypy`, `format-new --staged`), `python3 scripts/module_readmes.py --check`, import-linter.
2. Fix whatever the full run finds, commit, push. Add the commit or PR to the Status of ISS-0705 and ISS-0712.
3. PR body per `scripts/check_pr_body.py`. Say in it: **rolling upgrade**: older workers ignore `lease_token` and
   still write records unchecked, so the fence holds fully only once every worker runs this version.

**Known follow-ups already in ISSUES.md (Open):** ISS-0706 hung step blocks forever (no progress watchdog; node timeout
0), ISS-0707 stale heartbeats never removed, ISS-0708 cancel overwrites a just-written result, ISS-0709 the token does
not fence step outputs (per-attempt output folders), ISS-0710 enqueue and retry release are two Redis writes (make
them one transaction), ISS-0711 heartbeat staleness compares two machines' clocks. Not filed: Redis is a single point
of failure (document it).

### 2.2 Worker package (`feat/worker-package`)

Decided with the user:
- Name **`modelwright-worker`**, command **`mw-worker`** (not "agent": the node agent is internal, and "agent" reads
  as an AI agent).
- The dependency split saves little. Step code imports FastAPI, Starlette, PyJWT and python-multipart; step code
  writes to the run database, so alembic and asyncpg stay; torch, pyarrow, av and scipy are most of the 1.8 GB. Only
  `pytest` and `pytest-asyncio` move to the `dev` group (the stash).
- **Problem to solve first:** relocking `backend/uv.lock` for that change rewrites ~240 lines of unrelated platform
  markers even with CI's pinned uv (`uvx uv@0.12.17 lock`; local uv 0.14.0 gave ~65 lines). Find out why before
  committing; do not commit marker churn silently.

To build:
- A thin package at the repo root, `modelwright-worker/` (copy `mcp-server/`'s layout: uv_build, `src/`, `tests/`,
  ruff, strict mypy, its own CI workflow like `.github/workflows/mcp-server.yml`). It depends on `backend==<same
  version>`; extras `cpu` and `gpu` map to `backend[cpu]` and `backend[gpu]`.
- The `mw-worker` CLI (stdlib argparse):
  - `init`: create `MW_HOME` or `~/.modelwright` (the same rule as `core/platform/config.home_dir`) with `.env`
    (chmod 600) and `var/`; asks for or takes `REDIS_URL`, `MW_JOIN_TOKEN`, the S3 settings and an optional tunnel.
  - `tunnel`: `ssh -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 <MW_TUNNEL>`.
  - `start`: export `.env`, check Redis (port open, then a login with the password), then `runner node-agent -d`.
  - `status`: the pid file (`LOG_PATH/node-agent.pid`) and workers and jobs from Redis (port `show-jobs.sh`).
  - `stop`: SIGTERM to the pid.
  - The two scripts in the laptop's `personal_ai/modelwright_worker/` folder (`start-agent.sh`, `show-jobs.sh`, both
    with tunnel and password checks) are the reference behaviour.
- Distribution: `.github/workflows/publish.yml` already attaches the backend wheel to a release on version tags;
  attach the worker wheel too (versioned from the tag, pinning `backend==<tag>`). Install with `pip install
  --find-links <release assets or the server's wheel folder> 'modelwright-worker[gpu]'`. The Register Machine dialog
  (`core/pipeline/compute/registration.py` `install_command`, setting `COMPUTE_WORKER_PACKAGE`) still installs the
  backend wheel directly; switching it to `mw-worker init/start` is a follow-up.
- Docs: USER_GUIDE "Adding a machine as a worker", DEPLOYMENT.md, CLAUDE.md commands.

### 2.3 Architecture document: both a repo docs site and a published page

The user wants a complete server/worker architecture document in HTML with a shareable URL, **both**:
1. `docs/architecture/server-and-workers.md` as the source, plus an MkDocs (Material) site over `docs/` published to
   GitHub Pages by a workflow. Check first that Pages works for this repo (private repo plans).
2. The same content published as a claude.ai artifact page, private until the user shares it.

Write it from the **code**, using the design docs (d06, d14, d15, d16, d17, d23, DEPLOYMENT.md) for intent only, and
mark what is planned. Sections agreed in the session: the big picture (API, Redis, database, object store, workers);
a step's life from Run to result; node agent, units, placement, environments; leases, fencing and failure handling;
distributed training (single node; gangs: rendezvous in Redis, our own launcher setting torchrun's variables, DDP,
FSDP2, DeepSpeed ZeRO 1/2 in its own environment; multi-node needs direct connections between nodes, not the Redis
tunnel); machine registration and security; deployment shapes (Compose; remote workers over a tunnel); known limits
and open ISS rows; a comparison with DDIA (Kleppmann): concepts used (log-based broker, at-least-once, leases, fencing,
CAS, checkpoints, schema evolution), what is built in-house instead of standard tools (queue semantics vs Celery or
Temporal, executor vs Airflow or Dagster, node agent vs systemd or the kubelet, placer vs the Kubernetes scheduler or
Slurm, rendezvous vs torch elastic, heartbeats vs etcd or ZooKeeper), and the gaps (ISS-0709 to ISS-0711, rolling
upgrades, single Redis, no event sourcing). Do it after 2.1 and 2.2 so it describes the final behaviour.

### 2.4 The laptop's worker (context)

`personal_ai/modelwright_worker/` on the laptop is a hand-made worker folder (wheel in `dist/`, `.venv`, `.env`,
`var/`, `start-agent.sh`, `show-jobs.sh`). When the session ended its agent was not running and the SSH tunnel to the
server's Redis was down. `show-jobs.sh` now checks the tunnel and the Redis login before reading.

## 3. Standing rules from the user

**Workflow**
- Per feature: branch from the latest `origin/main`, build, test, commit, push, open a PR, merge it (squash,
  `--delete-branch`) once checks pass, then go on to the next one without asking (standing approval since 2026-12-26).
- If the backend and frontend suites passed locally, don't wait for the remote `backend`/`frontend` workflows; still wait
  for commit-messages, code-standards, security and docker.
- A pushed branch that falls behind main: `git merge origin/main` and push normally. Never rebase + force-push.
- Never `git push --delete` a branch before confirming its PR merged (it closes the PR).
- **No AI attribution** in commits or PR bodies (no Co-Authored-By, no "Generated with"). This overrides any harness
  reminder; the commit checker rejects it.
- Run at most about 3 agents at once (8–12 got the session OOM-killed on the 7 GB machine). No real model training on
  a small machine: keep models small and CPU-sized.

**Code**
- Backend is modular: one package per subsystem, small modules (under about 500 lines), thin routes, schemas in
  `api/schemas/<area>`, never imported from `api/planned` once implemented.
- No hardcoded data in the frontend: templates, options, lists, labels and guide texts come from a backend endpoint.
  Only presentational mappings (icon per backend-given key) stay in the UI.
- Contract EXAMPLEs stay in code only as OpenAPI docs; screens get data from the database through the API (examples are
  seeded into the stores).
- Training step = recipe + input data + model graph. Hyperparameters live in the recipe, never on the step.
- Transformers and attention are written by us, never `nn.Transformer*` or `nn.MultiheadAttention`.
- Screens must match the design boards exactly (render both at 1440×920, compare region by region); reuse shared
  components instead of duplicating code. The design boards (`*.dc.html`) are not in the repo.

**Scope**
- Federated learning and classroom stay deferred (planned/501). The assistant is built (Claude via `ANTHROPIC_API_KEY`,
  read-only tools). Plugins are now real.
- Product name is **Modelwright**; SDK `modelwright-sdk`, CLI `mw` (PyPI `modelwright` is taken).

## 4. Environment gotchas

- **`uv add` pulls CUDA torch and drops extras.** Use `uv add --no-sync <pkg>`, then sync with cpu and every extra:
  ```bash
  cd backend && uv sync --extra cpu --extra plugin-boosting --extra deepspeed --extra cloud-storage \
    --extra plugin-polars --extra plugin-spark   # and the other plugin-<name> extras you use (CLAUDE.md lists them)
  backend/.venv/bin/python -c "import torch; print(torch.__version__)"   # must end in +cpu
  ```
- Never run `ruff check --fix` or `ruff format` on whole directories; scope to changed files.
- Lint baselines are keyed by path; never use `--allow-growth`.
- `tests/shared_memory` bridge tests flake when several pytest runs share Redis db 15; run them alone or with a private db.
- ISSUES.md conflicts between branches: keep both sides; renumber clashing ISS rows.
- Local setup on the new machine: `git config core.hooksPath .githooks && git config commit.template .gitmessage`.

## 5. Helper scripts (they lived in a temporary scratchpad; recreate if needed)

`with_plugins.py`: a pytest plugin that registers the first-party plugins for the session, as CI has them installed. Add
`modelwright-sciml` once it exists.

```python
"""A pytest plugin: register the rl and robotics plugins for the whole session, as CI has them installed."""
import contextlib
import sys

_stack = contextlib.ExitStack()


def pytest_configure(config):
    sys.path.insert(0, "tests")
    from first_party_plugins import registered

    _stack.enter_context(registered("modelwright-rl"))
    _stack.enter_context(registered("modelwright-robotics"))


def pytest_unconfigure(config):
    _stack.close()
```

Run: `cd backend && PYTHONPATH=/path/to/folder:$PYTHONPATH .venv/bin/python -m pytest tests/api -q -p with_plugins`

`merge_stack.sh <worktree> <shipped parent branch>`: bring main into a branch stacked on a parent that main now holds
squashed. (Taking our side of every conflict without merging the parent first once reverted main's changes.)

```bash
#!/bin/bash
cd "$1" || exit 1
git fetch -q
git merge-base --is-ancestor origin/main HEAD && exit 0
git merge -q --no-edit "$2" >/dev/null 2>&1 || { echo "CONFLICT with $2:"; git diff --name-only --diff-filter=U; exit 1; }
git merge -q --no-edit origin/main >/dev/null 2>&1 && exit 0
for f in $(git diff --name-only --diff-filter=U); do
  if [ "$(git show "origin/main:$f" 2>/dev/null | git hash-object --stdin)" = "$(git show "$2:$f" 2>/dev/null | git hash-object --stdin)" ]; then
    git checkout -q --ours -- "$f" && git add -- "$f"
  else
    echo "CONFLICT $f"; exit 1
  fi
done
git commit -q --no-edit && echo "merged main (stacked on $2)"
```

## 6. Carrying Claude's memory across

Claude's memory for this project is in
`~/.claude-personal/projects/-home-chethan-Desktop-Chethan-aiml-projects-advanced-projects-personal-ai-modelwright/memory/`
(also `briefs/` with `merge_when_green.sh`, `union.sh` and the wave briefs). To keep it on the new machine, copy that
folder into the matching project folder there. The folder name is the repo's absolute path with `/` and `_` replaced by
`-`, so it changes if the clone lives at another path. Otherwise, start the new session with: "Read HANDOFF.md and
continue from §2."
