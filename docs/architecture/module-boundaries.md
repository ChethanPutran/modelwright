# Module boundaries

Layers, lowest first, one folder each under `backend/src/backend/core/` (`platform/`, `tenancy/`, `engines/`, `pipeline/` for
the engine layer, `features/`; legacy `models/`, `tasks/`, `rag/` stay at the top). A module may import only from its own layer or a lower one. Upward needs go through a registry
(plugin hook) or a contract in `platform`.

## L0 `platform`: shared kernel (small on purpose)
`core/platform/config`, `core/platform/database` (Base, Alembic history, URL), `core/platform/db`, `core/platform/sql_store`, `core/platform/exceptions`, `core/platform/logging_config`, `core/platform/background_jobs`,
`core/platform/settings_catalog`, `core/platform/storage`, `common/enums`, `utils`.
Rule: contains no product concepts (no "model", "dataset", "deployment"). Anything product-specific stays out.

## L1 `tenancy`: who is acting, in which project
`core/tenancy/identity` (store, auth, oidc), `core/tenancy/projects`, `core/tenancy/project_templates`, `core/tenancy/secrets`, `core/tenancy/audit`,
`core/tenancy/preferences`.
`auth <-> identity` is merged into one package, `store` below `auth` and `oidc`. The upward imports into the engine are gone
(the shared SQL foundation moved to `core/platform/database`).

## L2 `engines`: ML implementations, pure libraries
| Module | Purpose | Notes |
|---|---|---|
| `core/engines/ml` | corpus, preprocess, tokenizer, trainer, evaluate, optimize, serving for language models | |
| `core/engines/model_studio` | graph IR, components, validator, codegen, graph trainer (graph eval/optimize: `ml/evaluation`, `ml/optimization`) | `lm <-> model_studio` is circular (see item 3) |
| `core/engines/data_collection` | scrapers, polite HTTP, collector | |
| `core/engines/datasets`, `core/engines/model_import` | data and model ingestion | |
| `core/engines/ml/inference` | batch inference over a stored model | moved from `core/features/inference` |
Rule: engines never import `engine`, `api`, `controllers`. They report progress through `RunHooks`
(already the case for `lm`).

## L3 `engine`: pipeline kernel
`core/pipeline/engine` (orchestrator, executor, scheduler, control, artifact_resolver, stage_catalog, run_store),
`core/pipeline/engine/orchestration`, `core/pipeline/execution` (workers, job queue; sees the executor only through `ports.EventEmitter`),
`core/pipeline/compute`, `core/pipeline/step_resources` (samples GPU, CPU and RAM around every step: the handler base
class uses it, so it sits with the engine); `core/engines/runs` (the pipeline/node/edge vocabulary, no logic) is imported by all of them.
Rule: never imports `core/features/stages` or `core/pipeline/engine/orchestration` (loaded by name, `plugins.py`); `handlers/registry.py` loads the stage handler factory by name, so the engine depends on
the contract `() -> {node type: BaseHandler}`. Public surface: `PipelineOrchestrator`, `controls`, `BaseHandler`,
`set_handler_factory`, the job/run models.

## L4 `features`: things built on runs and artifacts
`core/features/stages` (one stage handler per module: the adapters between a node and the engines), `core/features/registry`, `core/features/checkpoints`, `core/features/deployment`, `core/features/workspace` (overview, search, notifications, sidebar), `core/features/samples`, `core/features/labeling`, `core/features/inference` (batch job history), `core/features/rollouts`, `core/features/monitoring`, `core/features/sweeps`,
`core/features/automations`, `core/features/bundles`, `core/features/reports`, `core/features/data_pipelines`, `core/features/data_sources`,
`core/features/training` (estimates), stage config shells.
Rule: may import L0 to L3. They must not import each other's private modules; today `rollouts` imports
`deployment`, `lm`, `monitoring`, `registry` and `monitoring` imports `deployment`, `evaluation`: acceptable
direction, keep it one way.

## L5 `delivery`
`api/routes`, `api/schemas`, `controllers`, `dependencies`, `main.py`, `seed`.
Rule: nothing below imports upward. `api/schemas` is a contract layer and may be imported by anyone (item 6).

## Frontend
`pages/<Feature>` own their screens; `components/`, `hooks/`, `services/api.jsx`, `utils/` are shared. Rules: a page
never imports another page; shared code never imports a page; backend data and option lists stay backend-driven
(`CLAUDE.md`).

## How the rules are enforced

`backend/.importlinter` holds one contract per layer (forbidden upward imports) plus "`core.engines.ml` stays free of Model Studio
and the engine". CI job `architecture` runs `lint-imports`. The `ignored_imports` lines are the known violations: delete a
line when you fix it, never add one. Packages not listed in a layer (`core/models`, `core/tasks`, `core/rag`, legacy)
are unconstrained.
