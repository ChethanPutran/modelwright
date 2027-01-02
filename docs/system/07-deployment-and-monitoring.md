# Deployment and monitoring

A deployment turns a stored model into an HTTP endpoint. The platform then counts its requests, looks for drift, raises
alerts, and can move traffic to a newer version step by step.

## In short

- **Register, then deploy.** The registry numbers a model's versions, and only one version is in production at a time.
- **The server is a container** holding the model and a small web server, with the same PyTorch version that trained it.
- **Clients call the endpoint directly.** Keys, limits and counters live in the model server, so it keeps answering while the
  platform is down.
- **Monitoring is pull-based.** Once a minute the platform reads each server's counters.
- **Rollouts go in stages** and turn back by themselves when a guardrail is broken.

```mermaid
flowchart LR
  C["Client<br/>with an API key"] -->|"POST /predict"| R["Model server<br/>version 1"]
  R -->|"10 % during a rollout"| N["Candidate<br/>version 2"]
  R -.->|"/metrics, every minute"| MC["Collector<br/>in the API process"]
  N -.->|"/metrics"| MC
  MC --> DB[("Counts per minute,<br/>drift, alerts")]
  DB --> RC["Rollout controller"]
  RC -->|"more traffic,<br/>or back to version 1"| R
  DB --> UI["Monitoring screen"]
```

## The model registry

A registered model has a name, a task and numbered versions. A version points at the files a run produced and keeps the run
and step that made them. Its stage is staging, production or archived. Promoting a version to production archives the one
before it.

Each version has a **model card**: what it is for, its data, metrics and limits. The card can be exported as PDF. The
Export screen lists the formats a version can be written in.

## Where a model can be served

| Target | How | State |
|---|---|---|
| This machine | Docker containers, one per replica | Built in |
| Kubernetes | A Deployment and a Service. Applied with `kubectl`, or written as files for you to apply | Built in |
| SageMaker, Azure ML, Vertex AI, Hugging Face Endpoints | A managed endpoint in your account | Cloud plugin, not yet tried against the real services (ISS-0197) |
| Edge device | | Planned |

| Model server | For | Comes with |
|---|---|---|
| Built-in server | Every model the platform trains | Core |
| vLLM | Large language models on a GPU, with the OpenAI API | Serving plugin |
| TorchServe, Triton, ONNX Runtime server | | Planned |

## Calling a deployment

| Route | Answers |
|---|---|
| `POST /predict` | Predictions. All built-in servers have it |
| `POST /generate` | Text, from a model that writes |
| `POST /fill-mask` | The missing word, from a BERT-style model |
| `POST /caption` | A caption, from a vision-language model |
| `GET /health`, `GET /info` | Whether it runs, and what it serves |

```bash
curl -X POST "$ENDPOINT/predict" -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"inputs": [{"area": 120, "rooms": 4}]}'
```

A model assembled from a plugin's components takes `{"records": [{field: value}]}` instead; `GET /info` lists the
fields. The deploying machine needs the plugin installed.

### What the server enforces

| Setting | Default | When it is exceeded |
|---|---|---|
| API key required | Off | 401 |
| Requests per minute, per key | Off | 429 |
| Requests at the same time, per replica | Off; once on, 32 more may wait | 503 |
| Time per request | 60 s | 504 |
| Size of a request | 10 MB | 413 |
| Browser origins allowed | None | The browser blocks the call |

Keys are personal. The platform shows a key once and keeps only its hash, and the model server gets only hashes as well.
Keys and limits change without a restart.

A container gets 2 CPUs and 2 GB of memory by default and listens on this machine only. Opening it to the network, using
GPUs and running up to eight replicas are settings of the Deployment step.

## Monitoring

| What | How it is measured |
|---|---|
| Requests, errors, latency | Counters in the server, stored per minute for 30 days |
| Prediction drift | Today's mix of predicted classes against the classes in the evaluation data |
| Input drift | Recent inputs against a reference saved during training, per feature and overall |
| Replicas | Restarts, and servers that stop answering |

A new deployment starts with four alert rules, which you can change:

| Rule | Limit | For | Severity |
|---|---|---|---|
| Error rate | 1 % | 5 minutes | Critical |
| Slowest 5 % of requests (p95 latency) | 200 ms | 10 minutes | Warning |
| Drift score (PSI) | 0.2 | 30 minutes | Warning |
| Replica restarted | Once | At once | Critical |

With **Store inputs** on, a sample of the requests is kept for a set number of days, so you can test the next version with
real traffic.

## Rollouts

| Strategy | Default stages |
|---|---|
| Canary | 10 % for 2 hours, 25 % for 2 hours, 50 % for 4 hours, then all |
| A/B | 50 % for a day, then all |
| Blue-green | All at once, with the way back open |

Clients keep using the same address. Each replica passes the chosen share of requests to the candidate, and answers them
itself when the candidate cannot be reached. Two guardrails watch the candidate by default: errors above 1 % and p95
latency above 200 ms. You can pause, promote or roll back at any time.

## Batch inference

For a whole dataset you do not need an endpoint. The Batch Inference step writes one prediction per row to
`predictions.jsonl`. You can read the results while it runs, and a stop keeps what was written.

## Where the code is

| Part | Code |
|---|---|
| Registry and model cards | `core/features/registry/` |
| Images and server templates | `core/engines/ml/serving/` |
| Docker, Kubernetes, keys, stored inputs | `core/features/deployment/` |
| Metrics, drift, alerts | `core/features/monitoring/` |
| Rollouts | `core/features/rollouts/` |
| Design | [D26](../design/d26-model-serving.md) |

## Limits

- After a completed rollout the old replicas stay and pass every request on to the new version. They are not replaced or
  removed (ISS-0170).
- Language models have no input drift.
- Monitoring covers Docker and Kubernetes deployments. Cloud endpoints show their status only.
