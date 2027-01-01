# Backend and API

The backend is one FastAPI application, built in layers that may only use the layers below them. The same code also runs
the workers and the deploy runner, each as its own process.

## In short

- **One application, several programs.** The API, the workers and the deploy runner start from the same package.
- **Five layers in the core.** A check in CI fails when a lower layer imports a higher one.
- **Routes are thin.** They check the request and hand it to a controller or a feature.
- **511 operations on 432 paths,** all under `/api/v1`, with interactive documentation at `/docs` in development.
- **Long work never runs in a request.** It becomes a job or a run, and the request returns its id.

```mermaid
flowchart TB
  A["api, controllers, dependencies<br/>routes, schemas, wiring"]
  F["features<br/>stages, registry, deployment, monitoring,<br/>data pipelines, sweeps, plugins"]
  P["pipeline<br/>run engine, scheduler, placement, compute"]
  E["engines<br/>training, Model Studio, datasets,<br/>data collection, data generation"]
  T["tenancy<br/>users, projects, secrets, audit"]
  L["platform<br/>settings, database, storage"]
  A --> F --> P --> E --> T --> L
```

## The layers

| Layer | Knows about | Must not know about |
|---|---|---|
| `core/platform` | Settings, the database, files | Users, models, pipelines |
| `core/tenancy` | Users, roles, projects, secrets, the audit log | Models, pipelines |
| `core/engines` | How to train, evaluate, collect, generate, draw | Runs and steps |
| `core/pipeline` | How to run a graph of steps, here or on workers | What a stage does inside |
| `core/features` | What users see: stages, registry, deployments, sweeps | HTTP |
| `api`, `controllers`, `dependencies` | HTTP, and how the parts are connected | |

Trainers need to report progress and notice a stop, but they may not import the pipeline layer. They get a small object,
`RunHooks`, with two functions: one to report and one to ask whether to go on. That is why the same trainer runs in a test,
in the API process and on a worker.

## How a request travels

1. **CORS** decides whether a browser page may call the API.
2. **Sign-in.** The token is checked, the project is read from `X-Project-Id`, and the caller's role in that project is
   compared with what the route needs.
3. **Route.** FastAPI checks the body against a Pydantic model.
4. **Work.** A controller or feature does it. Blocking work goes to a thread.
5. **Audit.** Writes that matter, such as a new token or a deleted dataset, are recorded with their outcome.

| Answer | Meaning |
|---|---|
| 401 | No token, or a wrong one |
| 403 | Your role does not allow it, or you are not in the project |
| 404 | It does not exist in this project |
| 409 | Someone saved a newer version, or the thing is busy |
| 422 | The request is not valid. The answer names the field |
| 503 | The database is busy. Try again in a moment |

## The API by area

| Area | Operations | Paths start with |
|---|---|---|
| Pipelines and runs | 59 | `/pipelines` |
| Datasets, sources, pipelines, generators, labeling | 79 | `/datasets`, `/data-sources`, `/data-pipelines`, `/data-generators`, `/labeling-tasks` |
| Model Studio | 38 | `/model-studio`, `/model-graphs` |
| Recipes, sweeps, experiments | 29 | `/recipes`, `/sweeps`, `/experiments` |
| Models and deployments | 50 | `/models`, `/deployment`, `/rollouts` |
| Compute | 30 | `/compute` |
| Users, projects, secrets, audit | 39 | `/auth`, `/projects`, `/secrets`, `/audit` |
| Settings and plugins | 24 | `/settings`, `/plugins` |
| Everything else | 163 | One group per stage, and the smaller features |

Live updates use WebSockets: `/ws/client/{id}`, `/ws/executions/{id}` and `/ws/jobs/{id}` for progress, and
`/api/v1/model-graphs/{id}/live` for shared editing.

## What runs inside the API process

Besides answering requests, the process keeps these tasks going:

| Task | Every | Does |
|---|---|---|
| Pipeline engine | Always | Starts steps and records results |
| Metrics collector | Minute | Reads model servers, then updates drift, alerts and rollouts |
| Automations | Minute | Fires rules that are due |
| Sweeps and experiments | While one is active | Starts and watches their runs. They continue after a restart |
| Machine sampler | While the server runs | Records how busy each machine is |

Because of this the API runs as one process. Several copies would each start the same work.

## Where the code is

| Part | Code |
|---|---|
| Start and shutdown | `main.py` |
| Routes and their models | `api/routes/`, `api/schemas/` |
| Import rules | `backend/.importlinter` |
| Each package's facts | The `README.md` in its folder |
| Design | [Module boundaries](../architecture/module-boundaries.md), [D18](../design/d18-api-and-plugins.md) |
