# Modelwright, the complete system

Modelwright is a web platform that takes you from raw data to a model that answers requests. You draw each stage on a
canvas, and the server runs it, records it and lets you repeat it.

## In short

- **One web app and one API.** Everything on the screens goes through the same REST API that scripts can use.
- **Work is a pipeline of steps.** A step takes the outputs of earlier steps, runs on this server or on another machine,
  and leaves its files, metrics and logs behind.
- **Models come three ways:** a language model trained or fine-tuned with Hugging Face libraries, a network you draw in
  Model Studio, or a classical estimator such as a random forest.
- **The core is small, and plugins add the rest.** 28 plugins ship with the platform, from audio and robotics to vLLM.
- **It starts on one machine with no setup,** using SQLite and a folder. Redis, Postgres, object storage and more
  machines are added when you need them.

```mermaid
flowchart LR
  subgraph use["Who uses it"]
    B["Browser"]
    P["Python SDK,<br/>mw command"]
    M["Chat assistant<br/>through MCP"]
  end
  subgraph server["Server"]
    API["API process<br/>routes, features,<br/>pipeline engine"]
    DB[("Database<br/>runs, users, registry")]
    F[("Files<br/>datasets, models")]
  end
  subgraph work["Where work happens"]
    W["Steps<br/>in the API process<br/>or on workers"]
    MS["Model servers<br/>Docker, Kubernetes,<br/>cloud"]
  end
  B --> API
  P --> API
  M --> API
  API <--> DB
  API <--> F
  API --> W
  W <--> F
  API --> MS
```

## From data to an answer

| Stage | What you do | What comes out | Page |
|---|---|---|---|
| Get data | Upload, import, collect, generate or label it | A dataset with numbered versions | [Data](04-data.md) |
| Prepare it | Clean, filter, join and split it in a data pipeline | A new dataset version that remembers how it was made | [Data](04-data.md) |
| Design a model | Draw a network, start from a template, or name a pretrained model | A checked model graph, or a model name | [Model Studio](05-model-studio.md) |
| Train it | Pick a recipe and run it, or sweep its settings | Weights, metrics and checkpoints | [Training and evaluation](06-training-and-evaluation.md) |
| Judge it | Evaluate on held-out data and compare runs | A report with slices and pass criteria | [Training and evaluation](06-training-and-evaluation.md) |
| Release it | Register a version and deploy it | An HTTP endpoint with keys and limits | [Deployment and monitoring](07-deployment-and-monitoring.md) |
| Watch it | Read latency, errors and drift, and roll out a newer version | Alerts, and a safe way back | [Deployment and monitoring](07-deployment-and-monitoring.md) |

To see it work, open **Projects** and start the sample **House prices**. It creates a project with a small table, a model
graph and a pipeline of three steps: Model Graph, Training, Evaluation. On the development server the run finished in
about two seconds.

## The pages

| Group | Page | The question it answers |
|---|---|---|
| Start | Overview (this page) | What is Modelwright, and how do the parts fit together? |
| | [Pipelines and runs](02-pipelines-and-runs.md) | What happens between **Run** and a result? |
| Build | [Screens](03-screens.md) | What is on each screen? |
| | [Data](04-data.md) | How does raw data become a dataset version? |
| | [Model Studio](05-model-studio.md) | How does a drawing become a trained model? |
| | [Training and evaluation](06-training-and-evaluation.md) | How is a model trained, tuned, compared and made smaller? |
| | [Deployment and monitoring](07-deployment-and-monitoring.md) | How is a model served, watched and replaced? |
| Inside | [Backend and API](08-backend-and-api.md) | How is the server code organised? |
| | [Servers and workers](../architecture/server-and-workers.md) | How do steps run across machines, and what if one fails? |
| | [Storage and database](10-storage-and-database.md) | What is kept where, and what needs a backup? |
| Extend and operate | [Plugins](11-plugins.md) | What can be added, and which plugin adds it? |
| | [SDK, assistants and automations](12-sdk-assistants-automations.md) | How do programs and assistants use the platform? |
| | [Projects, users and security](13-projects-users-security.md) | Who may do what, and what is protected? |
| | [Status and known limits](14-status-and-limits.md) | What is built, and what is not? |

## Words used everywhere

| Word | Meaning |
|---|---|
| Project | The workspace that owns datasets, graphs, pipelines, runs, models and secrets. Every request works in one |
| Pipeline | A saved graph of steps, with a history of its revisions |
| Stage and step | A stage is a kind of work, such as Training. A step is one use of it in a pipeline |
| Run | One execution of a pipeline. Its steps, settings, metrics and logs are kept |
| Artifact | A file or folder that a step produced |
| Recipe | Saved training settings that several pipelines can share |
| Model graph | A network drawn in Model Studio |
| Model version | A numbered entry in the model registry that points at a trained model |
| Deployment | A model version, or a model folder, being served |
| Worker | A process that runs steps, on this machine or another |

## About these pages

They were written from the code on 2027-01-01 (`main` at `70c44ad2`), and the counts come from the running application.
`ISS-NNNN` is a row in the [issue list](../design/ISSUES.md). Code paths are under `backend/src/backend/` unless they
start with another folder of the repository. For step-by-step help with a screen, read the
[user guide](../USER_GUIDE.md); to install the platform, read [Deployment](../DEPLOYMENT.md).
