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

The pipeline view of the web app (Code, `format=python`) writes the same calls for a saved pipeline.
