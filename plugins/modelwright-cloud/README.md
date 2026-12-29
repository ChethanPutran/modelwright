# modelwright-cloud

A Modelwright plugin for **machines and endpoints you pay a provider for**:

- **Deployment targets** of the Deployment step: AWS SageMaker, Azure ML, Google Vertex AI and Hugging Face Inference
  Endpoints. The step pushes the model, creates or updates the endpoint and waits for it; the Deployments screen shows
  its status, calls it and deletes it.
- **GPU rental** on the Compute screen: Lambda Cloud instances and RunPod pods that join as workers and are deleted
  again from the same screen.

These were part of the platform before this plugin and keep their ids, so saved pipelines, deployments and machines
work as before once it is installed. Docker on this machine, Kubernetes, GPU machines reached over SSH, and the S3,
Google Cloud Storage and Azure artifact stores need no plugin.

**Before you remove or disable it**, delete the endpoints and machines you no longer need: without the plugin the
platform cannot stop them, and the provider keeps billing them.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-cloud      # keep the other extras you use in the same command
```

Azure ML and Vertex AI need their own packages (`azure-ai-ml` and `azure-identity`, or `google-cloud-aiplatform`); the
Deployment form names what is missing. Accounts, credentials and settings: `docs/DEPLOYMENT.md` and the Compute chapter
of `docs/USER_GUIDE.md`.

The provider calls are tested against fake clients, not real accounts (ISS-0453).
