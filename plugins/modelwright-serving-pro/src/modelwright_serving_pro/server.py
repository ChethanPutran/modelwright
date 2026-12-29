"""The server in the vLLM image, on the platform's port. It starts vLLM on a port of the container only, and passes
requests on after ``server_metrics`` applied the deployment's keys and limits.

    GET  /health               503 until vLLM has loaded the model
    GET  /info                 model details
    POST /generate             {"prompt", "max_new_tokens", "temperature", "top_p"}, as the platform's text server
    POST /predict              {"inputs": str | [str], "parameters": {...}}
    POST /v1/chat/completions  the OpenAI API, streaming included
    POST /v1/completions
    GET  /v1/models

Copied into the image; the plugin only reads it as text.
"""

import asyncio
import json
import os
import signal
import subprocess
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import server_metrics
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/model"))
NAME = "modelwright"  # the one model vLLM serves; a request may name any
PORT = 8001
URL = f"http://127.0.0.1:{PORT}"
OPTIONS: dict[str, Any] = json.loads(os.environ.get("RUNTIME_OPTIONS") or "{}")
PRIVATE = ("API_KEY", "ROUTING_TOKEN", "POLICY_JSON")  # this server's, not vLLM's
MAX_PREDICT_INPUTS = 16
OK = 200
STARTED = time.time()


def command() -> list[str]:
    """How vLLM is started with the deployment's settings."""
    args = ["vllm", "serve", str(MODEL_DIR), "--host", "127.0.0.1", "--port", str(PORT), "--served-model-name", NAME]
    args += ["--tensor-parallel-size", str(OPTIONS.get("gpu_count") or 1)]
    args += ["--gpu-memory-utilization", str(OPTIONS.get("serving_gpu_share") or 0.9)]
    args += ["--dtype", str(OPTIONS.get("serving_dtype") or "auto")]
    if OPTIONS.get("serving_max_length"):
        args += ["--max-model-len", str(OPTIONS["serving_max_length"])]
    return args


async def _stop_with(vllm: subprocess.Popen[bytes]) -> None:
    """End this server when vLLM ends, so that Docker or Kubernetes restarts the container and shows why."""
    while vllm.poll() is None:
        await asyncio.sleep(1)
    print(f"vLLM ended with code {vllm.returncode}", flush=True)
    os.kill(os.getpid(), signal.SIGKILL)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    vllm = subprocess.Popen(command(), env={k: v for k, v in os.environ.items() if k not in PRIVATE})
    watch = asyncio.create_task(_stop_with(vllm))
    async with httpx.AsyncClient(base_url=URL, timeout=None) as client:
        app.state.client = client
        yield
    watch.cancel()
    vllm.terminate()


app = FastAPI(title="Modelwright model server (vLLM)", lifespan=lifespan)
server_metrics.install(app)  # keys, limits, request counters and GET /metrics


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = Field(50, ge=1)
    temperature: float = Field(0.8, ge=0)
    top_p: float = Field(0.9, gt=0, le=1)
    repetition_penalty: float = Field(1.0, gt=0)


class PredictRequest(BaseModel):
    inputs: str | list[str]
    parameters: dict[str, Any] = {}


@app.get("/health")
async def health(request: Request) -> JSONResponse:
    try:
        ready = (await request.app.state.client.get("/health", timeout=2)).status_code == OK
    except httpx.HTTPError:
        ready = False
    uptime = round(time.time() - STARTED, 1)
    return JSONResponse({"status": "ok" if ready else "loading", "uptime_seconds": uptime}, 200 if ready else 503)


@app.get("/info")
async def info(request: Request) -> dict[str, Any]:
    served = (await request.app.state.client.get("/v1/models")).json()["data"][0]
    config = json.loads((MODEL_DIR / "config.json").read_text())
    return {
        "architecture": (config.get("architectures") or [None])[0],
        "device": "cuda",
        "objective": "causal",
        "runtime": "vllm",
        "max_length": served.get("max_model_len"),
        "endpoints": ["/generate", "/predict", "/v1/chat/completions", "/v1/completions"],
    }


@app.get("/v1/models")
async def models(request: Request) -> Response:
    answer = await request.app.state.client.get("/v1/models")
    return Response(answer.content, answer.status_code, media_type="application/json")


async def _complete(client: httpx.AsyncClient, request: GenerateRequest) -> dict[str, Any]:
    started = time.time()
    body = {
        "model": NAME,
        "prompt": request.prompt,
        "max_tokens": request.max_new_tokens,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "repetition_penalty": request.repetition_penalty,
    }
    answer = await client.post("/v1/completions", json=body)
    data = answer.json()
    if answer.status_code != OK:
        raise HTTPException(answer.status_code, (data.get("error") or {}).get("message") or data)
    text = data["choices"][0]["text"]
    return {
        "prompt": request.prompt,
        "completion": text,
        "text": request.prompt + text,
        "tokens": data["usage"]["completion_tokens"],
        "seconds": round(time.time() - started, 3),
    }


@app.post("/generate")
async def generate(body: GenerateRequest, request: Request) -> dict[str, Any]:
    return await _complete(request.app.state.client, body)


@app.post("/predict")
async def predict(body: PredictRequest, request: Request) -> dict[str, Any]:
    texts = [body.inputs] if isinstance(body.inputs, str) else body.inputs
    if not texts or len(texts) > MAX_PREDICT_INPUTS:
        raise HTTPException(400, f"Send 1 to {MAX_PREDICT_INPUTS} texts in 'inputs'")
    try:
        wanted = [GenerateRequest(**{**body.parameters, "prompt": text}) for text in texts]
    except ValueError as exc:
        raise HTTPException(422, f"parameters: {exc}") from exc
    return {"predictions": await asyncio.gather(*(_complete(request.app.state.client, one) for one in wanted))}


@app.post("/v1/chat/completions")
@app.post("/v1/completions")
async def openai(request: Request) -> Response:
    """Passed on as it came, apart from the model's name; the answer is sent on as vLLM writes it."""
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(400, "The body is not JSON") from exc
    if not isinstance(body, dict):
        raise HTTPException(400, "The body must be a JSON object")
    client: httpx.AsyncClient = request.app.state.client
    call = client.build_request("POST", request.url.path, json={**body, "model": NAME})
    answer = await client.send(call, stream=True)

    async def chunks() -> AsyncIterator[bytes]:
        try:
            async for chunk in answer.aiter_bytes():
                yield chunk
        finally:
            await answer.aclose()  # also when the caller hangs up, which makes vLLM stop writing

    return StreamingResponse(chunks(), answer.status_code, media_type=answer.headers.get("content-type"))
