# Group 2 test report: Build

Run 2026-12-20 on branch `test/e2e-group12` (same stack as group 1). The Hugging Face Hub was reached for real (public read-only, no token): a search, a 1,066-row dataset import and `hf-internal-testing/tiny-random-bert`. No Anthropic or cloud call.

## Data sources and datasets
| # | Case | Result | ISS |
|---|------|--------|-----|
| 1 | Provider list, Hub search and filters | Pass | |
| 2 | Hub import of a missing dataset | Pass: job `failed` with "gated or private ... token" message | |
| 3 | Hub import of a real small dataset (rotten_tomatoes, validation) | Pass: job completed, dataset `table` v1 | |
| 4 | Hub import of a big dataset then stop | Pass: job `cancelled` ("Stopping", graceful) | |
| 5 | Unknown provider | Pass: 404 | |
| 6 | Create / edit / delete a storage connection | **Gap**: only `GET /connections` exists | ISS-0245 |
| 7 | Dataset upload CSV, image-folder zip (UI and API) | Pass | |
| 8 | Upload empty file, `.exe`, zip with `../` entry | Pass: 400 each, no file written | |
| 9 | Explore: details, statistics, quality, samples, versions (API); Preview/Statistics/Versions tabs (UI) | Pass | |
| 10 | Row count of a Hub (Parquet) dataset | **Fail then partly fixed**: showed 0 rows | ISS-0243 |
| 11 | Delete dataset (UI confirm and API), delete twice, other project | Pass: 204, 404, 404 | |
| 12 | Delete a dataset that a pipeline and a labeling task read | Allowed; readers fail clearly later | ISS-0244 |

## Labeling
| # | Case | Result | ISS |
|---|------|--------|-----|
| 13 | Create task (UI form and API), missing dataset, no classes | Pass (404, 422) | |
| 14 | Queue, open item, image content, annotate, unknown class rejected | Pass | |
| 15 | Skip, second labeler, disagreement list | Pass: one conflict reported with both labels | |
| 16 | Export (csv, label_studio) | Pass; `coco` is refused for a class-only task with a clear 422 | |
| 17 | Save dataset version: all-conflict set, then 8 labelled items | Pass: first fails "No labelled items to save" (correct), second completes and adds a version | |
| 18 | Delete own annotation, twice, other person's annotation | Pass: 204, 404, 403 | |
| 19 | Viewer annotate and delete | Pass: 403 | |
| 20 | Delete task | Pass | |
| 21 | Edit a task | **Gap**: no PATCH | ISS-0247 |
| 22 | Labeling a table dataset | Works (rows are items) | |

## Data pipelines
| # | Case | Result | ISS |
|---|------|--------|-----|
| 23 | Create (UI dialog and API), list, get, YAML | Pass | |
| 24 | Bad settings (operator, columns, format) | Pass: 400 with node and field | |
| 25 | Cycle | Pass: 400 "cycle through a, b" | |
| 26 | Preview a filter node and the split node; unknown node | Pass; bad source and bad column come back as diagnostics, not 500 | |
| 27 | Edit with `base_revision`; stale revision; no revision | Pass: 200 / 409 / 400 | |
| 28 | Build dataset (success) | Pass: `people_clean` v1, 175 rows | |
| 29 | Build with a source outside the allowed folders, with a missing column | Pass: job `failed` with the reason | |
| 30 | Build on an empty graph (UI) | Pass: 400, toast "Add a 'Write dataset' step" | |
| 31 | Stop a running build (2M rows) | Pass, but the stop took 16 s | ISS-0248 |
| 32 | Delete pipeline, twice | Pass: 204, 404 | |
| 33 | Add steps by dragging on the canvas | Not tested (drag and drop); steps were added through the API | |

## Model Studio
| # | Case | Result | ISS |
|---|------|--------|-----|
| 34 | Template instantiate for a dataset, wrong task | Pass; wrong task 400 | |
| 35 | Validate, dry run (forward pass), codegen | Pass | |
| 36 | Save, list, get, revisions, diff, code, delete | Pass | |
| 37 | Two sessions save the same graph | **Fail then fixed**: second save silently replaced the first. Now 409 and a toast, verified with two browser contexts | ISS-0240 |
| 38 | Presence (`/live`) with two people | Not verified: each caller saw only themselves in the API poll; the websocket/heartbeat path was not exercised | |
| 39 | Graph comments: add, reply, list, bad node 422, viewer 403 | Pass (resolve takes `{"resolved": true}`, not `status`) | |
| 40 | Custom component create, test, update, register, palette, delete, bad name, bad syntax | Pass with auth off. With auth on the test is refused (403, needs container isolation): correct and documented | |
| 41 | Custom component code runs with the server's rights when auth is off | Observation: an "Evil" component wrote a file. Documented limit of the no-auth local mode (d17), not logged | |
| 42 | Import `hf-internal-testing/tiny-random-bert` | Pass: graph `imp-tiny-random-bert` valid, code generated | |
| 43 | Import a tiny-GPT2 | **Fail then fixed**: HTTP 500 on analysis | ISS-0241 |
| 44 | Import a model with no `model_type` in its config | Misleading "needs its own modelling code" | ISS-0246 |
| 45 | Missing repo, `python_file`, `trust_remote_code` | Pass: 400 / 422 with reasons |  |

## Cross-cutting
| # | Case | Result |
|---|------|--------|
| 46 | Two editors, one saved pipeline (Builder definitions) | Pass: second save 409 |
| 47 | Two editors, one data pipeline | Pass: 409 |
| 48 | Viewer blocked on writes (API) | Pass, UI buttons not blocked (ISS-0231) |
| 49 | Project scoping of datasets, graphs, pipelines, labeling, components | Pass |

## Defects
Fixed: ISS-0240, ISS-0241, ISS-0242, ISS-0243 (partly). Open: ISS-0231, ISS-0244 to ISS-0248.
