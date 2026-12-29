# AGENTS.md: mandatory instructions for AI coding agents (Modelwright)

These rules apply to every AI coding agent (Claude Code, Codex, Cursor, Copilot and others) and to human contributors.
Read them before writing, changing or reviewing code.

- **What the project is, how to run it, architecture:** sections 1–3 of this file; more detail (key abstractions,
  configuration, how to add things) in `CLAUDE.md`, which applies to every agent, not only Claude.
- **Known issues and planned work:** `docs/design/ISSUES.md` (`ISS-NNNN`) and `TODO.md`.
- **Design record and target architecture:** `docs/design/` (start with `README.md`, `01-audit.md` for what exists today,
  and the D-document for the module you are changing).
- **User-facing docs:** `docs/USER_GUIDE.md`, `docs/DEPLOYMENT.md`, `ReadMe.md`.
- **Scoped rules:** a nested `AGENTS.md` (none yet) adds to this file and wins where it is more specific. If two files
  disagree, the closer one wins; if you cannot tell, ask.

## 1. What this project is

An end-to-end platform for building language models from a web UI:

data collection (multi-source scrapers) → preprocessing → tokenizer training → training / fine-tuning (full or LoRA)
→ evaluation → optimization (quantization, pruning, bf16) → deployment as a Docker model server.

Stages are composed into pipelines in the React builder and executed by the backend pipeline engine. A run can be
paused, resumed or stopped per run, per step and per scraper. In `shared_memory` mode, steps run on several worker
processes coordinated through Redis.

The long-term goal is the Universal Visual ML Development Platform in `docs/design/00-spec.md`. Most of that
(Model Studio, graph validation, code generation, distributed GPU training) does not exist yet. Check `01-audit.md` before
assuming a feature is there.

## 2. Commands

| Task | Command |
|---|---|
| Start the backend (FastAPI, reload, port 8000) | `scripts/start_backend.sh` |
| Start the frontend (Vite, port 3000) | `scripts/start_frontend.sh` or `cd frontend && npm run dev` |
| Full stack in Docker (UI, API, workers, Redis) | `docker compose up --build` (UI on :3000, API on :8000) |
| Backend tests | `cd backend && .venv/bin/python -m pytest tests -q` |
| One test file | `cd backend && .venv/bin/python -m pytest tests/pipeline_engine/test_lm_stages.py -q` |
| Frontend lint | `cd frontend && npm run lint` (CI: `python3 scripts/eslint_ratchet.py`) |
| Python lint / types | `backend/.venv/bin/python scripts/lint_ratchet.py ruff` / `... mypy` |
| Frontend build | `cd frontend && npm run build` |
| Frontend unit tests | `cd frontend && npm test` (node:test over `frontend/tests/`, pure modules only) |
| Install backend deps | `cd backend && uv sync --extra cpu` (or `--extra cu` for CUDA PyTorch) |

The API is served under `/api/v1`. Interactive docs are at `http://localhost:8000/docs`.

## 3. Architecture map

```
backend/src/backend/
  main.py                      app, lifespan (starts the single PipelineOrchestrator via get_orchestrator())
  api/routes/                  HTTP routes per area (pipeline, data_collection, preprocessing, tokenization,
                               training, finetuning, evaluation, optimization, deployment, general, settings)
  controllers/                 request -> job creation/execution; no ML code
  common/enums.py              shared enums (NodeStatus, ExecutionEvent, JobType, ...)
  core/platform/config.py               settings (pydantic-settings, reads backend/.env)
  core/pipeline/engine/        orchestrator, executor, scheduler (memory reservation), control (pause/stop),
                               artifact_resolver (input wiring), stage_catalog (UI schema), handlers/ (BaseHandler, registry); core/features/stages/ (one handler per stage)
  core/engines/ml/                     runtime/ (RunHooks, record readers, graph loader), serving/ (Docker deploy), optimization/,
                               modalities/text/ (corpus, preprocess, tokenizer, trainer, evaluate)
  core/engines/data_collection/        scrapers, polite HTTP client, collector, progress tracker
  core/pipeline/engine/orchestration/  Redis-backed multi-worker execution
  stage config models           next to the implementation (source of defaults and limits): core/engines/ml/modalities/text/{preprocessing,tokenization}_config.py,
                               core/engines/ml/optimization/config.py, core/engines/ml/training/{config,finetuning_config}.py, core/engines/ml/evaluation/config.py, core/engines/data_collection/config.py
frontend/src/
  services/api.jsx             the only place that calls the backend
  constants/pipelineStages.js  stage id -> API calls; definitions are LOADED from GET /pipelines/stages
  pages/Dashboard/             builder, pipeline runs, history, active jobs, execution logs
  hooks/, utils/, components/  shared hooks (usePersistentState, useJobs, usePipelineRuns), helpers, boundaries
```

Legacy code that the live pipeline does not use: `core/models/`, `core/features/training/trainer.py`, `core/rag/`, `core/tasks/`,
Do not build new features on it. Ask before deleting it. (The `old/` experiments were removed on 2026-12-17; see ISS-0007.)

## 4. Working rules

- Follow the existing architecture and boundaries (section 7). Look for an existing model, enum, config field, helper or
  hook before writing one. Do not duplicate functionality.
- Make the smallest change that solves the task. Do not make drive-by renames, reformat files you only touch, or add
  "while I was here" edits.
- Do not add premature abstractions: no base class, factory or option for one caller. Remove dead code you create.
- Preserve backward compatibility of API fields, config keys and persisted frontend state (`modelwright.*` keys in
  localStorage) unless the task says otherwise.
- Never silently ignore an error. Never hardcode secrets, tokens, credentials or machine-specific paths.
- Old code predates these rules. New and changed code must follow them. Do not refactor unrelated code to comply.
- If a request conflicts with these rules, say so before proceeding.

## 5. Python (`backend/`)

Target Python 3.12. Every item applies to new and changed code.

**Naming.**
- Modules `snake_case`, classes `PascalCase`, functions and variables `snake_case`, constants `UPPER_SNAKE_CASE`.
- Non-public names start with `_`.
- Names say what the thing is (`execution_id`, not `eid` in new public code; no `data`, `obj` or `tmp`).
- Booleans read as questions (`is_running`).
- Exceptions end in `Error`.
- Test files are named `test_<module>.py`, and test functions `test_<behaviour_as_a_sentence>`.

**Types.**
- Annotate every parameter and return value, including `-> None`.
- Use built-in generics and unions in new code: `list[str]`, `X | None`. Existing code uses `typing.Optional/Dict`; leave
  it unless you are changing that code.
- `Any` needs a reason. Prefer a Pydantic model, a `Protocol` or a `TypedDict`.

**Data contracts.**
- Anything crossing a module, process or network boundary is a Pydantic v2 model: API bodies, stage configs, events and
  job metadata that the UI reads.
- Stage configs live next to their implementation (see the architecture map), with real constraints (`Field(ge=..., le=...)`). They are the single
  source of defaults, and the stage catalog reads them.
- A free-form `dict[str, Any]` is acceptable only at the edge (raw scraper payloads, user JSON settings) and is validated
  into a model as soon as possible.

**Enums.**
- A fixed set of states, kinds or event names is an enum in `common/enums.py` (shared) or in the owning module (private).
- Compare with the member, not the string literal.
- Do not make an enum for an open set, such as scraper ids, which come from the registry.

**Constants.**
- A literal used in more than one place, or whose meaning is not obvious, is a named constant with a unit
  (`HEALTH_TIMEOUT_SECONDS = 120`).
- Or it is a field in the config model when an operator should be able to change it.

**Docstrings and comments.**
- Every new module and class has a docstring saying what it is responsible for.
- Public functions have one unless the name and types say everything.
- Comments explain WHY (a constraint, a workaround, a rejected alternative), never WHAT the next line does.
- No commented-out code.

**Logging.** Use the stdlib: `logger = logging.getLogger(__name__)`, configured by `core/platform/logging_config.py`.
- No `print()` in `src/`.
- Log with context and at the right level.
- Use `logger.exception` inside `except`.
- Never log secrets, API keys or whole documents.
- Progress the user should see goes through the stage reporter (`BaseHandler._report`), not only the log.

**Errors.**
- Raise the most specific exception.
- Translate with `raise NewError(...) from err`.
- A broad `except Exception` is allowed only at a real boundary (route, handler, background task, scraper loop). It must
  log and then re-raise, convert to a failed job state, or return a defined fallback. Never `except: pass`.
- Error messages tell the user what to do ("dataset_path is empty and no upstream step produces clean_data").

**Async.**
- Do not block the event loop. Run CPU or GPU work and blocking IO in a thread (`BaseHandler._run_with_progress`,
  `asyncio.to_thread`).
- Keep a reference to every `asyncio.create_task`, and cancel it on shutdown or stop.

**Imports.** Absolute imports (`from backend.core.engines.ml.modalities.text import trainer`). No wildcard imports. No import-time side effects
(no network, model loading or file writes at import). Heavy ML imports (`torch`, `transformers`) belong inside the
functions of `core/engines/ml` or handlers where practical, so the API starts fast.

## 6. JavaScript / React (`frontend/`)

- React 19 + Vite + MUI v9 (style props go in `sx`, also inside `slotProps`). Follow `eslint.config.js`, including the React compiler rules.
  - Do not call setState synchronously in effects unless unavoidable.
  - Use no refs during render.
  - Keep non-component exports out of component files (fast-refresh rule).
- **Backend-driven UI.** Stage names, fields, options, defaults and disabled "coming soon" choices come from
  `GET /api/v1/pipelines/stages` (`backend/src/backend/core/pipeline/engine/stage_catalog.py`).
  - Never hardcode option lists or defaults in the frontend.
  - Add them to the config model or catalog instead.
  - Read defaults with `stageFieldDefault()`.
- **API calls** go through `services/api.jsx` only.
- **No blank screens.** Wrap new sections in `SectionBoundary`. Show loading, empty and error states. Persist state the user
  would lose on reload with `usePersistentState`.
- `camelCase` for variables and functions, `PascalCase` for components and their files, hooks named `useX` in `hooks/`.
- The ESLint baseline (`scripts/lint_baseline/eslint.json`) is empty since ISS-0009 was fixed: any error fails CI
  (`scripts/eslint_ratchet.py`). Do not hide errors by disabling rules.

## 7. Architecture boundaries (do not cross)

- **Request flow:** route → controller → orchestrator or handler → `core/engines/ml` / `core/engines/data_collection`.
  - Routes validate input and shape responses. They hold no ML or business logic.
  - `core/engines/ml` contains plain functions and classes with no FastAPI, pipeline-engine or Redis imports. It receives a
    `RunHooks(report, control)` for progress and pause/stop.
- **Adding or changing a stage** touches, in this order:
  1. the config model;
  2. the `core/engines/ml` (or other core) implementation;
  3. the handler in `core/features/stages/` (registered in `core/features/stages/__init__.py`);
  4. `INPUT_FIELDS` / `NODE_OUTPUTS` in `artifact_resolver.py` if it consumes or produces artifacts;
  5. `stage_catalog.py` for the UI;
  6. `startApi/statusApi` in `frontend/src/constants/pipelineStages.js` if it is a new stage id;
  7. tests.
- **Run control:** pause, resume and stop go through `core/pipeline/engine/control.py` (`controls`) and the orchestrator's
  `control_*` methods.
  - Long-running work must check its control (scraper `checkpoint()`, trainer callback) so pause and stop work.
  - Never mutate job or node state directly to fake a stop.
- **Artifacts** pass between steps by reference (`@stage:<id>:<name>`) or by auto-wiring from upstream
  `node.metadata["output"]`. Do not have handlers guess paths in `data/` or `models/`.
- **Deployment targets:** Docker (`local`), `kubernetes` and the cloud targets of `plugins/modelwright-cloud`
  (one module per provider behind `CloudTarget`; SDKs imported lazily; credentials only as `secret://NAME`) are
  implemented. Planned targets live in `PLANNED_TARGETS` and must fail with a clear "planned, not implemented" error,
  not silently.
- **Configuration** comes from `core/platform/config.py` settings and `backend/.env` (secrets). Add new keys to the settings model.
- **Model files:** prefer safetensors. `torch.load` of pickled modules (quantized models) is allowed only for artifacts
  this platform produced. Never load a user-supplied pickle in the API process.

## 8. Security

- `backend/.env` holds secrets. It is git-ignored and must never be committed, printed or copied into docs, logs or tests.
- Do not add credentials to code, compose files or fixtures. Use environment variables with placeholders in
  `.env.example`.
- Scrapers must stay polite: rate limits, timeouts and robots handling in the HTTP client. Do not remove these to speed up
  a test.
- User or plugin code must not run inside the API process (see `docs/design/d17-security-and-isolation.md`).

## 9. Testing

- Every behaviour change or fix has a test that fails without it. Cover the normal case, edge cases and the failure path.
- Use the fixtures in `backend/tests/conftest.py`.
  - No real network, LLM downloads or Docker daemon in the default test run. Use tiny models built from config,
    local fixture data and mocks.
  - Mark anything else explicitly.
- Never weaken, skip or delete an assertion to get a change through. A failing test is information.
- Tests are deterministic: wait on events or state, not on `sleep` for ordering. Clean up temp dirs, tasks and containers.
- UI changes: run `python3 scripts/eslint_ratchet.py`, `npm test` and `npm run build`. For flows that matter (run a pipeline, pause or stop, reload),
  check them in a browser or with a headless check.

## 10. Documentation and the design record

- **Issues:** every bug found or fixed, design/code mismatch, missing test or piece of debt gets a row in
  `docs/design/ISSUES.md` (`ISS-NNNN`, never reused or deleted). A fix updates the row's Status with the cause, the
  change, the test that proves it, and the commit.
- **TODO:** planned work that is not a defect goes in `TODO.md`. Tick items when done, with the commit.
- A `TODO` comment in code must reference an `ISS-NNNN` or a `TODO.md` item.

- Architecture or interface changes update the matching document in `docs/design/` in the same branch. When a feature
  moves from Missing to Done or Partial, also update the audit in `01-audit.md`.
- User-visible behaviour updates `docs/USER_GUIDE.md`. Update a module's `README.md` when its interface changes: write the text above the `module-facts` marker by hand and
  regenerate the block below it with `python3 scripts/module_readmes.py` (CI checks it). A new package gets a README the
  same way.

## 11. Git

- Commit or push only when asked. Work on a feature branch, not `main`.
- **Do not add AI attribution** of any kind to commit messages or PR descriptions: no "Generated with ...",
  "Co-Authored-By: <AI>" or similar. The commit checker rejects these lines.
- `__pycache__/` and `*.pyc` are git-ignored; never force-add them.
  Stage files explicitly (`git add <path>`), not `git add -A`.
- Never commit `backend/.env`, model weights, datasets, `mlruns/`, `logs/` or `frontend/dist/`.

## 12. Commit messages and pull requests

Conventional Commits, enforced by `scripts/check_commit_msg.py` (types, scopes and the length limit are defined there):

```
<type>(<scope>): <imperative description, lower case, no period, <=100 chars>

<optional body: what and why>
```

- Types: feat, fix, docs, refactor, perf, test, build, ci, chore, revert, style.
- The scope is optional, but if present it must be one of the listed ones: a stage (`data-collection`, `preprocessing`,
  `tokenization`, `training`, `finetuning`, `evaluation`, `optimization`, `deployment`), an area of the backend (`api`,
  `config`, `lm`, `pipeline`, `orchestration`, `shared-memory`, `scheduler`, `settings`, `security`, `storage`), an area of
  the frontend (`frontend`, `builder`, `runs`, `ui`), a platform module spanning both (`model-studio`) or the repo (`design`, `deps`, `docker`, `scripts`, `tests`, `ci`).
- Leave a blank line between the subject and the body. Add `!` after the type or scope, plus a `BREAKING CHANGE:` line, for
  incompatible changes.
- Local check (fast feedback, bypassable): `git config core.hooksPath .githooks && git config commit.template .gitmessage`.
- Server-side enforcement: `.github/workflows/commit-messages.yml` (`commits` and `pr-title` jobs). Make them required
  status checks. Merges are squash-only, with the PR title as the commit message, so the PR title follows the same pattern.
- **PR description structure** (checked by `scripts/check_pr_body.py`, CI job `pr-body`). Use
  `.github/PULL_REQUEST_TEMPLATE.md`. These `##` sections are required, in this order, each non-empty ("None" is a valid
  answer):
  1. **Summary:** one or two sentences: what the PR does and its user-visible effect.
  2. **Why:** the problem or request; `Closes #N`.
  3. **Changes:** grouped bullets (Backend, Frontend, Docs / design, Repo / CI).
  4. **Testing:** the commands run with their results, and manual checks.
  5. **Issues and follow-ups:** `ISS-NNNN` rows opened or closed, `TODO.md` items, known gaps.
  6. **Breaking changes and migration:** API, config, env, file layout or persisted-state changes, and what to do.
  7. **Security impact:** new endpoints, file or network access, code execution, secrets, Docker.
  8. **Checklist:** the template's boxes.
- One topic per PR. No AI attribution in the description.

## 13. Tools and how they are enforced

| Concern | Tool | Command | Enforcement |
|---|---|---|---|
| Python lint (bugs, imports, typing syntax, prints, swallowed errors, annotations, module docstrings, magic numbers) | ruff (`ruff.toml`) | `backend/.venv/bin/python scripts/lint_ratchet.py ruff` | Ratchet: pre-commit hook and CI `code-standards / ruff` |
| Python format | ruff format | `backend/.venv/bin/python -m ruff format <file>` | New files only: pre-commit and CI |
| Static types | mypy (`strict`, `backend/pyproject.toml`) | `backend/.venv/bin/python scripts/lint_ratchet.py mypy` (about 2 min) | Ratchet, CI `code-standards / mypy` (advisory for now) |
| Backend tests | pytest | `cd backend && .venv/bin/python -m pytest tests -q` | CI `backend / tests` (with Redis) |
| Frontend lint | ESLint | `python3 scripts/eslint_ratchet.py` | Ratchet, CI `frontend / lint-build` |
| Frontend build | Vite | `cd frontend && npm run build` | CI `frontend / lint-build` |
| Backend image | Docker | `docker build backend` | CI `docker / build` (build only, nothing pushed) |
| Commit messages, PR title, PR body | `scripts/check_commit_msg.py`, `scripts/check_pr_body.py` | see section 12 | commit-msg hook; CI `commit-messages` |

One-time setup per clone: `cd backend && uv sync` (installs ruff and mypy from the dev group) and
`git config core.hooksPath .githooks && git config commit.template .gitmessage`.

**The ratchet.** `scripts/lint_baseline/{ruff,mypy,eslint}.json` count the findings that already exist, per file and
rule. A check fails only when a (file, rule) pair has more findings than its baseline, so a new file must be completely
clean and a legacy file you touch must not get worse.
- You may fix legacy findings in code you are already changing. Then run `scripts/lint_ratchet.py <tool> --update` (or
  `scripts/eslint_ratchet.py --update`) to lock the improvement in. `--update` refuses to record a rise.
- Do not use `--allow-growth`, `# noqa`, `# type: ignore` or `eslint-disable` to hide a new finding. If a rule is wrong
  for a place, change the config, with a comment saying why, in its own reviewed change.

## 14. Before you say you are done

1. Re-read your diff: right layer, no duplicated logic, no hardcoded UI options, no stray debug code, no unrelated edits.
2. Run the backend tests for the area you touched, and the full suite for cross-cutting changes.
3. `scripts/lint_ratchet.py ruff` (and `mypy` for typed changes) report no new findings, and new Python files are
   formatted. For frontend changes, `scripts/eslint_ratchet.py` passes and `npm run build` passes.
4. Docs, the design record, `docs/design/ISSUES.md` and `TODO.md` are updated where behaviour, architecture or known issues changed.
5. Report honestly: what you ran, what failed, what you could not run, and any existing problem you noticed but left.

**These rules are mandatory for all new code, modifications, refactoring and reviews.**
