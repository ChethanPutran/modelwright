# Screens

The web app has one screen per job. Its forms, options and defaults come from the server, so a screen only offers what
the server can do.

## In short

- **The sidebar follows the work:** data, then models, then training, then models in use.
- **A browser works in one project at a time.** Changing the project reloads the app in it.
- **Forms come from the backend.** A new stage option appears without a change in the web app.
- **Live pages update by themselves,** over a WebSocket and by asking again at intervals.

```mermaid
flowchart TB
  P["Projects"] --> O["Overview<br/>Runs, Compare, Checkpoints"]
  O --> D["Data<br/>Datasets, Data Pipeline,<br/>Sources, Generators, Labeling"]
  O --> B["Build<br/>Pipeline Canvas, Model Studio,<br/>Templates, Automations"]
  O --> T["Train<br/>Recipes, Sweeps"]
  O --> S["Models in use<br/>Models, Evaluation, Deployments,<br/>Batch Inference, Artifacts"]
  O --> A["Workspace settings<br/>Team, Secrets, Plugins, Audit log,<br/>API and SDK, Compute, Settings"]
```

## What each screen is for

### Home

| Screen | Use it to |
|---|---|
| Projects | Create, open or delete a project, or start from a sample |
| Welcome | Take the tour or build a guided project step by step |
| Overview | See what the project holds and what happened last |
| Runs | Follow active runs, read history and logs, and open a run |
| Compare | Put runs side by side: settings, metrics and curves |
| Checkpoints | See a training step's checkpoints, resume from one, or promote one to a model version |

### Data

| Screen | Use it to |
|---|---|
| Datasets | Upload data, look at samples and statistics, run quality checks, compare versions |
| Data Pipeline | Clean and combine data as a graph, with a preview after every step |
| Sources | Search dataset hubs and connect storage such as S3 |
| Generators | Describe data to generate, preview it and run it |
| Labeling | Label images or table rows with a team (Labeling plugin) |

### Build and train

| Screen | Use it to |
|---|---|
| Pipeline Canvas | Draw, save, check and run a pipeline |
| Model Studio | Draw a network, see its shapes and code, and check it |
| Components | Browse the building blocks, and write your own |
| Import model | Open a torchvision, timm or Hugging Face model as a graph |
| New model | Answer a few questions and get a fitting starter graph |
| Templates | Start from a ready pipeline |
| Automations | Start work on a schedule or an event (Automations plugin) |
| Recipes | Save training settings and reuse them |
| Sweeps | Search for better settings |

### Models in use

| Screen | Use it to |
|---|---|
| Models | See registered models, their versions, stages, cards and export formats |
| Lineage | See what a dataset, model or deployment came from |
| Evaluation | Read a report: metrics, confusion matrix, slices, examples |
| Deployments | Start, stop, try and configure an endpoint, and manage its keys |
| Monitoring | Watch traffic, latency, errors and drift, and set alerts |
| Rollout | Replace a model version in stages |
| Batch Inference | Predict a whole dataset |
| Artifacts | Find and download what steps produced |

### Workspace

| Screen | Use it to |
|---|---|
| Team and access | Manage members, roles, invites and API tokens |
| Secrets | Store credentials that steps use by name |
| Plugins | Install, enable and disable plugins |
| Audit log | See who changed what |
| API and SDK | Copy code for your project |
| Compute | See machines, workers, queues, quotas and costs (administrators) |
| Settings | See the configuration and change a part of it (administrators) |
| Bundles, Classroom, Federated | Move a project between servers, teach a course, or train over several sites |

Some screens need a plugin. Without it the screen still opens and says which plugin to install.

## How the web app works

- **Start.** The app first loads the stage catalog, then the page you asked for. Each page is a separate file that loads
  on the first visit.
- **Every request** carries your token, when sign-in is on, and the project's id. All requests are in
  `frontend/src/services/api.jsx`.
- **Live updates** arrive over a WebSocket at `/ws`. Pages with running work also ask the server again at intervals. They
  ask less often when nothing is running, and not at all while the tab is hidden.
- **Streams.** The assistant's answers and followed logs arrive as server-sent events.
- **Working together.** Everyone who opens the same model graph sees the others' changes as they are made. Comments and
  notes can be attached to project objects, and `@name` notifies a person.
- **In your browser** the app keeps only conveniences, such as the chosen project, the theme and an unsaved draft.

It is built with React 19, MUI 9, React Flow for every canvas, and Vite. In Docker, nginx serves the files and passes
`/api` and `/ws` on to the API. It also serves this documentation at `/docs/`.

## Where the code is

| Part | Code |
|---|---|
| Routes and start | `frontend/src/App.jsx`, `frontend/src/main.jsx` |
| Sidebar | `frontend/src/navigation/sections.js` |
| One folder per screen | `frontend/src/pages/` |
| Shared parts | `frontend/src/components/`, `frontend/src/hooks/` |
| Screen contracts | [D21](../design/d21-screen-api-contracts.md) |
