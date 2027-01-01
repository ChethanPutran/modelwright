# Status and known limits

No screen waits for a missing backend, but not every part has been proven in real use. This page says what you can rely on,
what to test first, and what is missing.

## In short

- **Solid:** the path from data to a deployed model on one machine, for tables, images and text.
- **Works, less proven:** several GPUs, workers on other machines, and Kubernetes.
- **Written but never tried live:** cloud endpoints, some data hubs, and the assistant's connection to Claude.
- **One setting to avoid:** DeepSpeed on a Model Studio graph, which gives a wrong model.
- **Not meant for** the open internet without sign-in and TLS, or for running code from people you do not trust.

```mermaid
flowchart LR
  subgraph s1["Use it"]
    A["Data pipelines<br/>Model Studio<br/>Training on one machine<br/>Evaluation, registry<br/>Docker deployments"]
  end
  subgraph s2["Use it, and test first"]
    B["Workers on other machines<br/>Several GPUs<br/>Kubernetes<br/>Rollouts"]
  end
  subgraph s3["Try it with care"]
    C["Training over machines<br/>Cloud endpoints<br/>Kaggle, OpenML<br/>Google and Azure storage"]
  end
  subgraph s4["Not built"]
    D["Edge devices<br/>TorchServe, Triton<br/>Zenodo"]
  end
  s1 ~~~ s2 ~~~ s3 ~~~ s4
```

## By area

| Area | State | What to know |
|---|---|---|
| Uploads, data pipelines, checks | Built | The Fill missing step can carry test values into the training rows (ISS-0724) |
| Dataset hubs | Partly | Hugging Face and torchvision are built in. Kaggle and OpenML need a plugin and were tested with stand-ins. Zenodo is planned |
| Model Studio | Built | Custom code can be trained only while sign-in is off |
| Training on one machine | Built | |
| Training on several GPUs | Partly | DDP and FSDP were proven on two GPUs. Avoid DeepSpeed on graphs |
| Training over several machines | Partly | Written, not yet tried on real machines (ISS-0472) |
| Evaluation and comparison | Built | |
| Docker deployments, keys, monitoring | Built | |
| Kubernetes deployments | Partly | The tests use a stand-in for `kubectl`. Stop and start were also run on a small cluster |
| Cloud endpoints | Partly | Written, never used against a real account |
| Workers on other machines | Built | See the failure table in [Servers and workers](../architecture/server-and-workers.md) |
| Sign-in, roles, secrets, audit | Built | Steps have no sandbox |
| Two copies of the API for high availability | Missing | One API process runs everything |

## Limits that matter most

Open problems as of 2027-01-01, the most serious first.

| Problem | What to do until it is fixed | Issue |
|---|---|---|
| DeepSpeed on a Model Studio graph gives a wrong model without an error | Choose DDP or FSDP | ISS-0720 |
| When the API process stops, active runs are interrupted | Use Retry. Finished steps are reused | |
| A step on a lost machine starts training from the beginning | Resume from a checkpoint by hand | ISS-0717 |
| A step that hangs is not stopped | Set `SHARED_MEMORY_NODE_TIMEOUT_SECONDS` | ISS-0706 |
| With workers, the API machine's free memory decides if a step may start | Give the API machine enough memory | ISS-0721 |
| Steps wait for unrelated steps that started with them | Split such work into separate pipelines | ISS-0716 |
| Redis grows with every step | Watch its memory and leave it room to grow | ISS-0718 |
| Mean, median and most frequent in the Fill missing step are taken from all rows, including test rows | Use a fixed value | ISS-0724 |
| After a rollout, old replicas stay and forward requests | Keep the new version's container, because the traffic goes to it. To end the forwarding, start a new deployment and move clients to it | ISS-0170 |

## How it is tested

- The backend has about 3,700 tests. They use tiny models and need no downloads. A pull request runs them on four
  machines.
- Every pull request is also checked for types, style, layer rules, known vulnerabilities and this documentation's links.
- Plugins, the SDK, the MCP server and the worker package have their own tests.

## Where to look for more

| You want | Read |
|---|---|
| Every known problem, open or closed | [Issue list](../design/ISSUES.md) |
| What the original plan asked for, compared with the code | [Audit](../design/01-audit.md) |
| What is planned next | [TODO.md](https://github.com/ChethanPutran/modelwright/blob/main/TODO.md) |
| Limits of running on several machines | [Servers and workers](../architecture/server-and-workers.md#8-known-limits) |
