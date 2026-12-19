# Group 1 test report: Home and projects

Run 2026-12-20 on branch `test/e2e-group12`. Stack: own backend (:8031, throwaway `RUNTIME_PATH`, SQLite run store, `ORCHESTRATION_BACKEND=local`), Vite preview (:3131), headless Chrome through Playwright, direct API calls with `httpx`. Auth was ON (three bootstrap-created people: admin, editor `developer`, viewer, plus a second editor) for the role cases and OFF for the browser flows. Scripts live outside the repo (scratchpad). "API" means a direct call, "UI" a browser run.

| # | Case | Steps | Expected | Result | ISS |
|---|------|-------|----------|--------|-----|
| 1 | Create project from scratch (API) | `POST /projects` name + description | 201, caller is admin | Pass | |
| 2 | Empty and duplicate name | `POST` with empty name, then with an existing name | 422 / 400 with a reason | Pass (UI shows the 400 inline in the dialog) | |
| 3 | Rename (API, UI) | `PATCH`; pencil icon > Save; empty name | New name shown; Save disabled on empty | Pass | |
| 4 | Default project protected | rename and delete `default` | 400 | Pass | |
| 5 | Delete empty project (UI) | trash icon > Delete | Gone from list and sidebar | Pass | |
| 6 | Delete non-empty project | `DELETE` on a project with datasets, graphs, pipelines | Refused with reason | Pass (409 "still has ..."; the UI dialog says only an empty project can be deleted) | |
| 7 | Delete the project the browser has selected | delete current project, reload `/overview` | Falls back to Default | Pass | |
| 8 | Create from template (UI) | New Project > Tabular model | Project created, lands on the template path | Pass: lands on Datasets empty state. A project "template" is a landing page, it adds no content | |
| 9 | Create from sample project (API) | `POST /sample-projects/house_prices/instantiate` | Project + dataset + saved pipeline | Pass (202, `pipeline_id` returned) | |
| 10 | "Copy a project" tile | open New Project dialog | Works or is marked coming soon | Pass: disabled "Coming soon: projects cannot be copied yet" | |
| 11 | Switch project (UI) | Open on a row | `X-Project-Id` changes, sidebar shows the project | Pass | |
| 12 | Project scoping | data, graphs, data pipelines, labeling tasks, saved pipelines, custom components made in project A listed in project B and default | Invisible; direct GET 404 | Pass for all six kinds | |
| 13 | Membership | add viewer to A, upgrade, remove; non-member | Non-member 403 and absent from the list; viewer reads only; developer cannot rename the project | Pass | |
| 14 | Viewer role, API | 22 write routes as a viewer | All 403 | Pass (`/model-studio/validate` is a read-style POST and was not counted; a viewer may create a token for themselves but not above their own role: 400) | |
| 15 | Viewer role, UI | open Datasets, Data pipelines, Labeling, Projects, Model Studio as viewer | Write buttons blocked | **Fail**: buttons stay enabled; the API answers 403 and the UI shows "Your role (viewer) does not allow this (write)" as a toast, nothing is written | ISS-0231 |
| 16 | Overview | `/overview` of a new project | Zeros, activity "Project ... created" | Pass | |
| 17 | Overview notes | write a project note | Saved | **Fail**: `notes` is always null and `PATCH` ignores it | ISS-0230 |
| 18 | Onboarding | `GET /onboarding`, dismiss, `/welcome` page | Steps reflect the project; dismiss persists | Pass. Dismissal is per person, not per project (by design) | |
| 19 | Task wizard end to end (UI) | `/new`: Tabular > Regression > dataset > MLP regressor > name > Open in Model Studio | Graph saved and opened | Pass: graph `wizard-mlp` saved, 4,417 params | |
| 20 | Wizard step text | Start-from step | Row count of the dataset | **Fail then fixed**: "1 rows" for a 175-row table | ISS-0242 |
| 21 | Wizard on a regression task | "Output classes" field | Hidden for regression | Observation: shown (with "taken from the dataset"), harmless, not logged | |
| 22 | Pipeline templates and instantiate | `GET /pipelines/templates`, instantiate `tabular_classifier` | 8 templates, stages returned | Pass | |
| 23 | Workspace sidebar and empty states | API | Counts and empty-state copy per project | Pass | |
| 24 | Notifications bell | page header | Exists | Seen ("10 unread"); content not tested here (group 5) | |

## Not tested here
- Multiple presence/cursors on the Overview page; copy-a-project (disabled in the product).
- Overview figures with real runs (group 3 and the demo seed cover them).

## Defects
ISS-0230 (open), ISS-0231 (open), ISS-0242 (fixed).
