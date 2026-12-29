# modelwright-serving-pro

A Modelwright plugin to serve **large language models with [vLLM](https://docs.vllm.ai)**: many requests at once on a
GPU, with the OpenAI API, so programs written for OpenAI work with your model.

In the Deployment step choose "vLLM (OpenAI-compatible API)" under *Serving*, turn on *Use GPUs*, and
set the memory limit to 8g or more (vLLM needs 2 GB for itself). The deployment answers:

- `POST /v1/chat/completions` and `POST /v1/completions` (streaming included), and `GET /v1/models`. The model's name in a
  request does not matter. Chat needs a model whose tokenizer has a chat template.
- `POST /generate` and `POST /predict`, as with the built-in server.

API keys (as `X-API-Key` or a bearer token), rate limits, stored inputs, logs and metrics work as for every deployment.

## What it serves

Language models that write text, in the Hugging Face format: trained from scratch, fine-tuned or imported, also pruned or
in half precision. Not models built in Model Studio, models that read images, fill-mask models, learned prompts or int8
models: the step says so before it builds anything. vLLM must know the architecture too; if not, the step fails with
vLLM's own message.

## Limits

- It runs on this machine or on Kubernetes, not on a managed cloud. Rollouts to a new version are not available; deploy
  the new version instead.
- A streamed answer counts against *Concurrent requests* only until it starts; vLLM queues requests itself.
- One GPU per container is tested. *GPUs per container* splits the model over several.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-serving-pro      # keep the other extras you use in the same command
```

It needs Docker with the NVIDIA Container Toolkit. The first deployment downloads vLLM's image (about 12 GB). With a
deploy runner (Compose), the plugin must be in the runner's image as well: name it in `PLUGINS` when you build.
