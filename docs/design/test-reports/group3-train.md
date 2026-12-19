# E2E test report: Group 3 (Train)

Date 2026-12-20. Branch `test/e2e-group3-train` (from `origin/main` at fcd59a2). Stack: own backend (port 8032, `ORCHESTRATION_BACKEND=local`, throwaway `RUNTIME_PATH`, SQLite run store), `vite preview` on 3132, demo project seeded with `python -m backend.seed`. Driven with direct API calls plus headless Chrome (Playwright). A tiny CPU shapes classifier (19.6k parameters, 120 images) was used for every run.

Legend: pass, FAIL (defect found), fixed (defect found and fixed on this branch), open (recorded, not fixed), not tested.

## Summary

- 9 defects recorded (ISS-0250 to ISS-0258): 6 fixed with tests, 3 left open (rerun missing, run delete/notifications, UI polish).
- Core flows work: recipe and sweep create, estimate, run, pause, resume, stop, delete; template pipeline run, pause, resume, stop, failure; compare; evaluation report and PDF; viewer role blocked on every write route; API killed (SIGKILL) mid-run and mid-sweep.
- Biggest finds: a recipe bound to a graph could never run (ISS-0250), the run detail answered 500 while paused (ISS-0252), and the Runs screen could not show a paused run (ISS-0254).

## Recipes

| Case | Steps | Expected | Result |
|---|---|---|---|
| List, create form | `GET /recipes`, `GET /recipes/forms/create`, UI New Recipe dialog | name, graph, dataset fields | pass |
| Create from settings | `POST /recipes` with graph, dataset, settings | 201, revision 1, yaml generated | pass |
| Create from YAML | `POST /recipes` with `yaml` only | 201 | pass |
| Create: both settings and yaml; unknown key; epochs -3; lr -1; missing name | API | 400 or 422 with a readable message | pass |
| Create with blank / 500-char name | API | 4xx | FAIL then fixed: ISS-0251 |
| Update (PUT) | change settings, same settings again, bad YAML, unknown id | new revision only when content changed; 400 on bad YAML; 404 | pass |
| Update in the UI | Form tab edit and Save; YAML tab Save with unknown key | revision count rises; error banner names `bogus_key` | pass |
| Estimate | `POST /recipes/{id}/estimate`, with unsaved overrides, with a bad batch size | formula figures; 400 for invalid | pass |
| Run (graph-bound recipe, defaults) | `POST /recipes/{id}/run` | training and evaluation complete | FAIL then fixed: ISS-0250 ('No data files in <folder>': the graph was trained as a text model) |
| Run, then evaluate | same, after fix | run completes with accuracy 0.75, evaluation report created | pass |
| Run with `compute_target_id` | API | 400 (not implemented) | pass |
| Run from the UI | Run button | redirect to Runs with the new run | pass |
| Delete | API and UI confirm dialog (Cancel keeps it, Delete removes it) | 204; runs and sweeps keep their results | pass |
| Delete a recipe a sweep uses | delete, then `train-best` | sweep stays; train-best answers 409 'recipe no longer exists' | pass |
| Project isolation | read a recipe from another project | 404 | pass |
| Two people editing at once | six parallel PUTs of one recipe | all succeed, no lost revision | FAIL then fixed: ISS-0255 (one 500, race on temp file). No conflict detection by design: last write wins (recorded in ISS-0255) |
| Recipe editor defaults | open a new graph-bound recipe | defaults shown | open: ISS-0258 (blank boxes, 'GPT' family) |

## Sweeps

| Case | Steps | Expected | Result |
|---|---|---|---|
| Create validation | unknown recipe, 0 or 100000 trials, 0 parallel, empty space, unknown key, low > high, grid on a continuous range, bad metric, empty name | 400 with a clear reason | pass except empty name: FAIL then fixed (ISS-0251) |
| Create and run | random, 3 trials, log-uniform lr (API and UI dialog) | trials run, best found, sweep completes | pass |
| Estimate | sweeps have no estimate route; the recipe estimate is the only one | n/a | not applicable (recorded) |
| Pause, resume, stop | API and UI buttons | status follows; stopped sweep marks live trial stopped | pass |
| Pause twice, bogus action, delete while running | API | 409, 400, 409 | pass |
| Train best | API and UI button | starts a run with the best params; redirects to Runs | pass |
| Delete | API and UI confirm | 204; 404 afterwards; trial runs kept | pass |
| Restart API mid-sweep (SIGKILL) | kill during trial 1 | sweep resumes; interrupted trial failed; later trials finish | pass |

## Training pipeline from a template

Template `image_classifier` instantiated with `POST /pipelines/templates/image_classifier/instantiate`, graph and dataset bound, deployment left out (Group 4). Saved as a pipeline definition and executed.

| Case | Steps | Expected | Result |
|---|---|---|---|
| Template list and instantiate | list, instantiate, unknown id | stages with catalog defaults; 404 | pass |
| Run to completion | 4 epochs, evaluate, quantize | completed, accuracy 0.75; identical rerun gives identical metrics (compare says matched) | pass |
| Pause and resume (run) | API | epoch counter freezes while paused, continues after | pass |
| Pause and resume (step) | API | training cannot pause mid-run; the note says so | pass |
| Run detail while paused | `GET /pipelines/executions/{id}` | 200 | FAIL then fixed: ISS-0252 (500) |
| Pause, resume, stop in the Runs screen | UI buttons | badge and button follow the state | FAIL then fixed: ISS-0254 |
| Stop | API and UI | cancelled; checkpoint kept; later resume answers 400 'nothing to resume' | pass |
| Deliberate failure: missing dataset path | run | failed, error names the path | pass |
| Deliberate failure: one-class dataset | run | failed, 'needs at least two class folders' | pass |
| Deliberate failure: learning rate 1e9 | run | refused before start with 400 naming the field | pass |
| Restart API (SIGKILL) while a run is paused, and while running | kill, restart | run marked interrupted, ended, steps not live | FAIL then fixed: ISS-0253 (steps 'running', control 'paused', no end time) |
| Restart then new run | start another run | works | pass |

## Runs, checkpoints, failure, compare, lineage, evaluation

| Case | Steps | Expected | Result |
|---|---|---|---|
| Runs list and filters | UI All / Active / Failed | counts and badges right | pass |
| Run detail, metrics, record, log summary, audit bundle | API | 200 with data | pass |
| Failure page | failed run in the UI and API | error, log excerpt, settings | pass; suggested fixes empty (known ISS-0092) |
| Failure of a run that did not fail | API | 404 'No step failed' | pass |
| Checkpoints screen | stopped run | list, size, retention panel; retention dialog saves | pass; chart clipped (ISS-0258) |
| Promote graph checkpoint | UI and API | model registered | open: refused with 'holds training state' by design, but the button is offered (ISS-0258) |
| Retention policy | `PUT /checkpoints/retention` | saved; developer role refused (403) | pass |
| Retry, Resume from here, Re-run with Determinism | click each | new run | FAIL, open: `/rerun` route does not exist (ISS-0256, extends ISS-0065 and ISS-0092) |
| Compare | UI default (3 latest) and API with `other=` | metrics and settings diff | pass; `other` is required in the API |
| Lineage | UI for latest model; API by `uri` | chain of report, model, run | pass |
| Evaluation reports | list, detail, mistakes, PDF (API and UI Export PDF), Share copies a link, other project 404 | as described | pass |
| Notifications | run finished and failed | one per run | pass; none for stopped or interrupted runs (ISS-0257) |
| Delete a run | API and UI | run removed | open: `DELETE` only cancels, no UI action (ISS-0257) |

## Roles and isolation

| Case | Result |
|---|---|
| Viewer (member of the project): read recipes, sweeps, runs, checkpoints, reports, estimate; every write route (recipes, sweeps, execute, stop, pause, delete, retention, promote) | pass: 200 on reads, 403 on writes |
| Viewer in the UI: write buttons are shown and answer 'Your role (viewer) does not allow this (write)' | pass for the error; buttons not hidden (ISS-0258) |
| Developer: recipe and sweep CRUD, stop a run, run controls; retention refused | pass |
| A user who is not a project member | pass: 403 on everything |
| Control or read a run from another project | pass: 404 |

## Not tested

Tabular, text and other templates; GPU or distributed settings; federated training; recipe YAML round trip of every field; a viewer's Checkpoints and Lineage screens in the UI; notification delivery to other users; Redis (`shared_memory`) orchestration (out of scope here).

## Changes on this branch

Fixes: `controllers/recipe_controller.py` (ISS-0250), `api/schemas/recipes.py` and `sweeps.py` (ISS-0251), `api/schemas/runs.py` (ISS-0252), `core/pipeline/engine/run_store.py` (ISS-0253), `frontend/src/pages/Runs/RunsView/index.jsx` (ISS-0254), `core/features/training/recipes.py` (ISS-0255). Tests added in `tests/api/test_recipes.py`, `tests/api/test_run_screens.py`, `tests/pipeline_engine/test_run_store.py`. Rows in `docs/design/ISSUES.md`.
