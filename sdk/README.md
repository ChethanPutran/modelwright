# modelwright-sdk

A small `httpx` client over the Modelwright REST API and the `mw` command.

```bash
pip install ./sdk            # or: uv pip install ./sdk
export MW_URL=http://localhost:8000/api/v1 MW_TOKEN=lft_...   # token only when the server has auth on
mw run my-pipeline           # start a saved pipeline and follow it
mw status                    # recent runs;   mw status <run-id> for one
mw logs <run-id> --tail 50
mw models                    # registered models;  mw datasets, mw deployments
```

```python
from modelwright import Client, Pipeline

client = Client()  # MW_URL, MW_TOKEN, MW_PROJECT
pipeline = Pipeline("demo").add_step("train", "training", settings={"epochs": 1})
run = client.pipelines.run(pipeline)  # a Pipeline, a saved pipeline's name or its id
print(client.runs.wait(run["execution_id"])["status"])
```

`client.runs` also has `detail(id)` (each step's state), `failure(id)`, `metrics(id)`, `logs(id)` and `control(id, action)`;
`client.pipelines.matches(name)` lists every saved pipeline of a name and `run_saved(id)` starts one by id.

Model graphs and experiments:

```python
package = client.studio.templates(modality="vision")[0]["package"]
assert client.studio.validate(package, dry_run=True)["valid"]
graph = client.graphs.create(package)
client.graphs.save(graph["id"], package, base_revision=graph["revision"])  # 409 when someone saved since
client.graphs.diff(graph["id"], base=graph["revision"])
experiment = client.experiments.create(
    "Wider", dataset="<dataset id>", seeds=[1, 2, 3, 4, 5], metric="accuracy", baseline="Paper",
    arms=[{"label": "Paper", "model_graph": graph["id"]}, {"label": "Wider", "model_graph": "<graph id>"}],
)
client.experiments.get(experiment["id"])  # control(id, "pause" | "resume" | "stop")
```

`client.studio` also has `capabilities()` and `components()`; `client.custom_components` creates, tests and registers the
project's own components.

The pipeline view of the web app (Code, `format=python`) writes the same calls for a saved pipeline.
