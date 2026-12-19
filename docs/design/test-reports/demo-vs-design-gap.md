# Demo project versus the proposed screens: gap report

Date: 2026-12-20. Group: gap-report. Redone on `main` at `fcd59a2` (after #140, "fill every screen of the demo
project"), plus the seed additions of this branch. The first pass was on a stale base and is superseded.

## How this was compared (and what could not be)

- **The design boards are not in the repository** (the only `dc.html` on the machine is the GNU `dc` manual). The
  reference is the API contract examples: the `EXAMPLE` records in `backend/src/backend/api/planned/` and
  `api/schemas/` (33 list-level constants and the per-model examples) and `docs/design/d21-screen-api-contracts.md`. So
  no side-by-side proposed render exists (ISS-0284); the comparison is example versus seeded API response versus the
  built screen (39 routes screenshotted at 1440x920, text extracted).
- Setup: fresh throwaway runtime, `python -m backend.seed` (no `--deploy`; 48 s), backend :8030, vite preview :3130,
  headless Chrome on the Demo project. Every GET list endpoint was compared with the size of its example.
- **`--deploy` was not run** (needs Docker; RAM was short). Its areas (deployments, monitoring, rollouts) are described
  from `seed/deployment.py` and `seed/rollout.py` and marked "(deploy)".
- The examples tell a retinal-imaging story (retina-classifier, fundus-2025, Asha, #ml-team); the demo is the generated
  "shapes" dataset. Names differ everywhere by design; counts, kinds, statuses and charts are what is compared.

Severity: High = main screen empty; Medium = a region the design shows is missing; Low = a count or cosmetic.
Fix: **seed** (data only), **feature** (code), **UI** (a screen bug).

## Result

On current main almost every screen has data. What #140 already covers: 9 real runs (7 completed, 1 failed, 1
stopped), 8 notifications, 5 evaluation reports, lineage, compare, one batch job, 4 model versions with a card and an
ONNX export, 21 audit events, 3 members and an invite, 2 tokens, 3 secrets, a custom component, a data pipeline with a
build (second dataset), an automation run and a bundle export. My earlier ISS-0280 and ISS-0283 (nothing runs, nothing
audited) no longer apply and are not carried over.

| Group | Screens with data matching the design's regions | Remaining gaps |
|---|---|---|
| Home | Projects, Onboarding, Overview (9 runs, headline-metric chart, production model, recent runs, activity), notifications (8), search | Notification "mentions": none (ISS-0283) |
| Data | Datasets x2 (explorer, versions, lineage), Data pipelines (1, built), Sources, Labeling | One storage connection (design 2), one labeler (design several) |
| Build | Model Studio, Import, Components (Custom 1), New, Templates, Automations (now 3; run history with 1 run), Pipeline Canvas | Automation statuses ok/fired need real firings |
| Train | Recipes, Sweeps, Runs, Compare (3-run chart), Checkpoints, Failed run, Lineage | One recipe |
| Ship | Models (now 4), Evaluation (confusion matrix, per class, hardest mistakes), Batch inference (120 predictions), Artifacts | Deployments, Monitoring, Rollouts empty without Docker (ISS-0280); Evaluation "Slices" and "Leakage check" empty (ISS-0282) |
| Admin | Settings, Access (tokens), Compute, Team (members, invite), Secrets (3), Audit (21), SDK, Bundles | Compute shows 1 machine, no GPU samples (design 4 machines); real hardware only |
| Not built | Federated, Plugins, Classroom: "not available yet" (501 contracts exist) | Known, d21 |

## Per screen (built, current seed)

| Screen | Design example shows | Built shows | Status |
|---|---|---|---|
| Overview | runs by status, headline metric by run, production model, recent runs, activity (5) | 9 runs (7/0/1), chart of runs #3..#9, shapes-classifier v1 with accuracy, 20 activity items | Match |
| Notifications | 6 (drift, mention, finished, failed, sweep, export) | 8 (run finished x7, run failed); 1 alert unread; no mention | Partial: ISS-0283 |
| Datasets | list, class balance, splits, quality checks, versions, lineage | 2 datasets (shapes 120, shapes-clean 204 rows with splits); "produced by Shapes: clean and split" | Match |
| Data pipelines | fundus-prep: 6 steps, per-step stats, preview | "Shapes: clean and split" 6 steps, preview and build done | Match |
| Sources | 6 providers, 2 connections, hub results | 6 providers, 1 local connection, live hub results | Low: second connection needs S3 credentials |
| Labeling | tasks with progress, labelers, agreement | 1 task, 8 of 120, 1 labeler, 0 disagreements | Low |
| Model Studio, Components, Templates, Import | canvas, 4 import sources, categories, Custom 1, 8 templates | same; comment thread on the head node added by this branch | Match |
| Automations | 4 (ok, ok, paused, fired) and a run history of 4 | 3 (all paused: disabled), history of 1 run | Low |
| Recipes, Sweeps | estimate, 18 trials, best 0.912, pruned 5, both charts | same (from the example) | Match |
| Runs, Compare, Lineage, Checkpoints, Failed run | run table, charts, failure diagnosis | 9 runs, 3-run compare, lineage graph, 1 checkpoint, failure analysis | Match |
| Models | 4 models, versions, stages, card, export | **4 models** (shapes-classifier 4 versions; 3 copies reusing its weights, labelled so) | Match after this branch |
| Evaluation | accuracy, per class, confusion matrix, slices, hardest mistakes, leakage | all except Slices (none: no metadata) and Leakage (not run) | Low: ISS-0282 |
| Batch inference | jobs, predictions, confidence | 1 job, 120 predictions | Match |
| Deployments, Monitoring, Rollouts | 2 deployments, 24-point latency charts, drift, alerts, rollout with 20-point series | empty states; (deploy): 1 deployment, buckets, default alert rules, 1 rolled-back rollout | Gap: ISS-0280 |
| Compute | 4 machines, utilization, queue 4, costs | 1 machine (real), no GPU samples, queue empty, $0 | Low, real hardware |
| Team | members with GPU hours, invites | 4 members, 1 pending invite; GPU hours "not reported yet" (no GPU) | Match |
| Secrets, Audit, SDK, Bundles, Access | list, events, steps, groups, tokens | 3 secrets, 21 events, project id, 12-item bundle, 2 tokens | Match |

## Changes on this branch

New `backend/src/backend/seed/extras.py`, called from the activity step and from the top-up of an existing demo:

1. Two more disabled automations (dataset change at 500 new images; weekly Monday 03:00): 1 to 3.
2. Three more registry models that reuse the weights of shapes-classifier versions (shapes-small v3 staging,
   shapes-baseline v2 archived, shapes-int8 v1 staging); their description says they are copies: 1 to 4 models.
3. One comment thread with a reply on the demo graph's head node (Model Studio comments).
4. **Top-up:** an existing demo project gets these rows on the next `python -m backend.seed`; each part skips what is
   already there, so the seed stays idempotent. A fresh project gets them in its first run.
5. Tests (`tests/seed/test_demo_seed.py`): the first run counts them (7 versions, 4 models, 1 comment); a demo with
   `shapes-small` and one automation removed is topped up with exactly those; the run after that changes nothing; the
   API lists 4 models and 3 disabled automations.

## ISS rows

ISS-0280 (deployments, monitoring, rollouts need Docker), ISS-0281 (residual count differences), ISS-0282 (evaluation
slices and leakage not seeded), ISS-0283 (mentions create no notification), ISS-0284 (design boards not committed),
ISS-0285 (`/data-pipelines/new`: not a defect).
