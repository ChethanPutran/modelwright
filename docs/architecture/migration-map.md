# Migration map

Priority 1 = needed to remove cycles (Step A). Priority 2 = layer grouping (Step B, mechanical).
"Ambiguous" rows are decisions for the owner, not assumed.

## Step A: break the cycles (small moves)

| # | Current | Proposed | Reason | Import changes | Risk |
|---|---|---|---|---|---|
| 1 | **done** `core/auth.py` + `core/tenancy/identity.py` + `core/oidc.py`; identity imported `hash_token`/`new_token` from auth | one `core/tenancy/identity/` package (`store.py`, `auth.py`, `oidc.py`); token helpers moved into `store.py`, so `auth` depends on `store`, not the reverse | removes auth <-> identity | about 6 files | low |
| 2 | **done** `core/tenancy/secrets` and `core/tenancy/identity` imports of `engine` | gone with the `core/platform/database` split (they only needed `migrate` and `default_url`) | remove upward imports | | low |
| 3 | **done** (see `modality-generalization.md` step 1): `lm/serving.py` imported `model_studio` | move graph-model serving to `model_studio/serving.py`; `lm` keeps LM serving. Image build selects by model kind | removes lm <-> model_studio | `deployment`, `inference` | medium (the server image copies `graph_runtime`; ambiguous: could also move shared helpers to a new `core/torch_common`; **decision needed**) |
| 0 | **done** `engine/run_store.py` mixed the shared SQL foundation with the run store (12 of the 28 upward imports) | `core/platform/database/` (`base.py`: `Base`, `migrate`, `default_url`, `MIGRATIONS`; `migrations/`); `RunStore` and lineage stay in `engine/run_store.py` | platform and tenancy stop importing the engine | 24 files | medium (Alembic path; tests for stamp and upgrade pass) |
| 4 | **done** `engine/models.py` (`job_view.py` stayed: it is engine-internal) | new `core/engines/runs/` (contracts only, no logic) | step_resources, checkpoints, inference, deployment, registry import vocabulary, not the engine | about 40 files | medium |
| 5 | **done** `engine/handlers/<stage>_handler.py` | `core/features/stages/<stage>.py` (features layer: a handler imports both the engine and the engine-layer packages, so it cannot live inside either); `registry.py` loads `backend.core.features.stages:build_node_handlers` by name | engine stops importing 25 packages | `registry.py`, 12 handlers, their tests | medium-high |
| 6 | `api.schemas` imports from `engine/base_handler.py`, `orchestrator.py` | move the shared schemas into `core/engines/runs/` contracts; `api/schemas` re-exports (keeps API unchanged) | removes api <-> engine | 4 files | low |
| 7 | `backend/config/*` stage defaults importing stage shells | read defaults through each stage's `config.py` via the catalog, not the reverse | removes config <-> engine | 2 files | low |
| 8 | **done** `import-linter` contracts (direction per layer, 28 known upward imports listed as `ignored_imports`) | `backend/.importlinter`, CI job `architecture` | stops regressions; the ignore list is the worklist for items 1 to 7 | CI | low |

## Progress of Step A (contract ignore list: 28, then 20, 3, now 0)

Done: `run_store` split (`core/platform/database`); `ConnectionManager` moved from `api/websocket.py` to `engine/connections.py`
(the orchestrator is bound through `manager.orchestrator_provider`, set in `dependencies/controller.py`); stage configs of
training, finetuning, deployment and inference moved to `core/engines/ml`; `folder_size` moved to `core/platform/storage/sizes.py`;
`workspace`, `samples`, `labeling` and `inference` (job history) are classified as features, not tenancy or engines.
Then: stage handlers to `core/features/stages` (item 5); checkpoint retention to `core/engines/ml/training/retention.py`, `EvaluationConfig` to
`core/engines/ml/evaluation`, `DataPipelineBuildConfig` to `core/engines/datasets`, and `job_builder` imports every stage config from its
home, not the `backend.config` facade. The ignore list is empty.

Last round (same-layer cycles): the run vocabulary `engine/models.py` moved to `core/engines/runs/models.py`; `execution`
depends on a `Protocol` (`execution/ports.py`) and not on the executor; the engine loads the Redis node dispatcher by name
(`engine/plugins.py`, like the handlers); `DEPLOYMENT_STEP` and `model_uri_of` moved into `registry/model_files.py`;
the metric tables moved to `core/engines/ml/evaluation/metrics.py` and `registry` reads evaluation reports through a protocol.

**Step A is complete: the package graph under `core/` has no cycles** (checked with an SCC scan; the contracts in
`backend/.importlinter` keep the layers and the five removed cycles from coming back).

## Step B: layer folders (done)

`core/<pkg>` moved to `core/<layer>/<pkg>` (`platform`, `tenancy`, `engines`, `pipeline` for the engine layer,
`features`) in one commit, with a script: relative imports that crossed a package were made absolute, then every
`backend.core.<pkg>` and `core/<pkg>` reference (code, tests, docs, `.importlinter`, compose, `alembic.ini`, lint
baselines) was rewritten. No re-export shims: nothing outside the repository imports `backend.core`. Contracts 1 to 5
now name whole layer folders. Adding `handlers/__init__.py` (it was a namespace package, invisible to import-linter)
exposed `BaseHandler -> step_resources`, so `step_resources` moved to the pipeline layer.

Later move (2026-12-20): the evaluation and optimization of models trained from Model Studio graphs moved from
`core/engines/model_studio/{evaluate,optimize}.py` to `core/engines/ml/evaluation/graph_model.py` and
`core/engines/ml/optimization/graph_model.py`. They only ever imported `core/engines/ml`, so `ml` stays free of Model
Studio; the evaluation and optimization stage handlers import them from there. No shims, no behaviour change.

## Ambiguous placement (needs an owner decision)

| File/package | Candidates | Why unclear |
|---|---|---|
| **decided** `core/pipeline/step_resources` | engine | the handler base class samples every step with it |
| `core/features/workspace` | tenancy vs features | mixes ACL with saved views |
| `core/features/data_sources` vs `core/engines/data_collection` vs `core/engines/datasets` | merge or keep | three packages in one pipeline stage family |
| `core/platform/storage` | platform vs engine | artifact hook around every handler |
| stage config shells (`finetuning`, `optimization`, `preprocessing`, `tokenization`, `evaluation`) | fold into the stage package | 17 to 350 lines each |
| `core/models`, `core/tasks`, `core/rag` | keep, delete | marked legacy; not removed without your OK |

## Not moved

Frontend (already per feature), `scripts/`, `docs/design/`, docker files, tests (they move with their packages in
Step B only).
