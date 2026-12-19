# Dependency graph

Method: AST scan of `from backend.<pkg> import ...` between top-level packages (core packages counted individually).
"module-level" imports create real import cycles; "lazy" ones (inside functions) only create design coupling.

## Today (layers drawn, cycles marked in red text as `<->`)

```
delivery   api, controllers, dependencies, main, seed
              |  \_____________________________  (api -> 41 core packages)
features   registry checkpoints deployment rollouts monitoring sweeps bundles step_resources ...
              |   ^__ <-> engine (registry, deployment, checkpoints, step_resources, training, inference)
engine     engine ---- imports 25 other packages (handlers) ----+
              ^                                                         v
engines    lm <-> model_studio     data_collection datasets inference labeling model_import
tenancy    auth <-> identity   secrets   projects   audit   workspace
platform   config db sql_store exceptions job_progress storage
```

## Circular pairs found (19) and their cause

| Pair | Module-level imports | Cause |
|---|---|---|
| api <-> engine | 13 / 2 | engine's `base_handler`, `orchestrator` import `api.schemas`; routes import engine |
| config <-> engine | 1 / 1 | `config/` stage defaults import every stage config shell; engine reads it |
| engine <-> checkpoints | 6 / 4 | handlers + `run_insights` import checkpoints; checkpoints import engine models |
| engine <-> step_resources | 3 / 0 (+lazy) | same pattern |
| engine <-> deployment, inference, training, registry, secrets | 1 each (+lazy) | handlers import their stage; stage imports engine job/run models |
| engine/orchestration <-> engine | | engine picks the backend; the backend runs engine steps |
| data_pipelines <-> engine | | data-pipeline handler |
| evaluation <-> engine / registry, deployment <-> registry | | registry written by stages, stages read registry |
| lm <-> model_studio | 1 / 3 | `lm/serving` embeds graph runtime; model_studio trainers reuse `lm` helpers |
| auth <-> identity | 4 / 1 | principal type and token check live on both sides |

Root causes (three, not nineteen):
1. Handlers live inside the engine (`engine/handlers/*`), so the engine imports every stage.
2. Shared run/job/view models (`engine/models.py`, `job_view.py`) are the engine's private files but are
   the common vocabulary of everyone above it.
3. The engine imports API schemas.

## Result of Step A

All 19 circular pairs are gone and `core/` has no strongly connected package set. The three root causes were fixed as
planned: handlers moved to `core/features/stages` (loaded by name), the run vocabulary to `core/engines/runs`, the engine no longer imports `api`.
`backend/.importlinter` has 10 contracts and no ignored imports; CI job `architecture` runs them.

## Target

```
delivery  ->  features  ->  engine  ->  engines  ->  platform
                 |            ^            |            ^
                 +------------+------------+------------+   (lower layers only; tenancy sits beside engines)
handlers: each stage package registers its handler with the engine at startup (engine never imports them)
```
Enforced by `import-linter` layer contracts (added in Step A, CI job `code-standards`).
