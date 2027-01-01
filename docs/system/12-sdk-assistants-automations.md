# SDK, assistants and automations

Everything you can do on the screens can also be done by a program. There are five ways in besides
the web app, and all of them respect the same roles and projects.

## In short

- **Python SDK** for notebooks and scripts, **`mw`** for the terminal.
- **MCP server** so that a chat assistant such as Claude can look at runs and start them.
- **Built-in assistant** that explains failures and drafts steps, which you accept or discard.
- **Automations** that start work on a schedule or after an event.

```mermaid
flowchart LR
  N["Notebook or script"] --> SDK["Python SDK"]
  TM["Terminal"] --> MW["mw command"] --> SDK
  CH["Chat assistant"] --> MCP["MCP server"] --> SDK
  SDK -->|"token and project"| API["REST API"]
  WEB["Web app<br/>and its assistant"] --> API
  AU["Automations"] -->|"inside the server"| RUN["Runs"]
  API --> RUN
```

## Which one to use

| You want to | Use |
|---|---|
| Build and compare models from a notebook | Python SDK |
| Start a saved pipeline from a script or CI job | `mw run` |
| Ask "why did last night's run fail?" in your chat tool | MCP server |
| Get help while you work on a screen | Built-in assistant |
| Retrain when new data arrives | Automations |
| Use another language | The REST API |

## Python SDK and `mw`

```bash
pip install ./sdk
export MW_URL=http://localhost:8000/api/v1
export MW_TOKEN=lft_...          # only when sign-in is on
mw run my-pipeline               # start it and follow it
mw status
mw logs <run-id> --tail 50
```

```python
from modelwright import Client, Pipeline

client = Client()
pipeline = Pipeline("demo").add_step("train", "training", settings={"epochs": 1})
run = client.pipelines.run(pipeline)
print(client.runs.wait(run["execution_id"])["status"])
```

The client also covers model graphs, custom components and experiments. A saved pipeline's **Code** view writes the SDK
calls that build it.

## Chat assistants through MCP

The MCP server is a small program of its own. It has twelve tools:

| To look | To act |
|---|---|
| `list_pipelines`, `list_runs`, `get_run`, `get_run_logs`, `get_run_metrics`, `explain_run_failure` | `start_pipeline` |
| `list_datasets`, `list_models`, `get_model`, `list_deployments` | `control_run`: pause, resume or stop |

It has no tool to delete, deploy or change users, secrets or settings. It uses its own Modelwright token, so give that token
the Viewer role to look, or Editor to start runs as well. The
[README](https://github.com/ChethanPutran/modelwright/blob/main/mcp-server/README.md) explains the setup.

## The built-in assistant

The Assistant plugin adds a chat to every screen. It reads your project through read-only tools, and answers with Claude
or with a model you run yourself behind an OpenAI-compatible API. Steps it drafts are checked against the stage catalog,
and nothing is saved, run or deployed until you do it.

What the assistant reads is sent to the model you chose. With Claude it leaves your machines, which is why the plugin is not
installed by default.

## Automations

An automation is a rule with three parts (Automations plugin):

| Part | Choices |
|---|---|
| When | A schedule, a finished run, a new dataset version, a missed target, drift, or a change in what a model was made from |
| If | For example: no run of this pipeline is active, or the dataset passes its checks |
| Then | Start a pipeline, promote its model if it is better, or notify |

The server looks once a minute. Every firing is kept in a history.

## Where the code is

| Part | Code |
|---|---|
| SDK and `mw` | `sdk/` |
| MCP server | `mcp-server/` |
| Assistant | `plugins/modelwright-assistant/`, `core/features/assistant/` |
| Automations | `plugins/modelwright-automations/`, `core/features/automations/` |

## Limits

- The assistant's connection to Claude was tested with a stand-in, not in a live conversation (ISS-0217).
