"""Server and Dockerfile templates for fine-tuned vision-language models (image captioning, D24 §6).

    POST /caption   {"image": base64, "prompt": str | null, "max_new_tokens": int}  -> {"caption": ...}
    POST /predict   {"inputs": base64 | [base64], "parameters": {"prompt", "max_new_tokens"}}
                    (the contract every modality serves) -> {"predictions": [{"caption": ...}]}

Images are refused before decoding when over 10 MB or 25 million pixels (``vlm_runtime.decode_image``); the prompt
defaults to the one the model was fine-tuned with. Source text of files copied into the image by
`deploy.build_context`; this module is never imported by the server.
"""

VLM_SERVER_PY = r"""
import json, os, time
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import server_metrics
import vlm_runtime

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/model"))
MAX_BATCH = int(os.environ.get("MAX_IMAGES", "8"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "128"))
torch.set_num_threads(int(os.environ.get("NUM_THREADS", "2")))

model, processor = vlm_runtime.load(MODEL_DIR, device=os.environ.get("DEVICE", "cpu"))
PROMPT = vlm_runtime.trained_prompt(MODEL_DIR)
STARTED = time.time()
SUMMARY = vlm_runtime.read_json(MODEL_DIR / vlm_runtime.SUMMARY_FILE)

app = FastAPI(title="Modelwright captioning server")
server_metrics.install(app)  # request counters, GET /metrics and the rollout traffic split

# Optional API key (ISS-0024): set API_KEY in the container to require it on every route but /health.
_API_KEY = os.environ.get("API_KEY", "")


@app.middleware("http")
async def require_api_key(request, call_next):
    if _API_KEY and request.url.path != "/health":
        import hmac

        given = request.headers.get("x-api-key") or request.headers.get("authorization", "").removeprefix("Bearer ")
        if not hmac.compare_digest(given.encode(), _API_KEY.encode()):
            from fastapi.responses import JSONResponse

            return JSONResponse({"detail": "Missing or wrong API key"}, status_code=401)
    return await call_next(request)


class CaptionRequest(BaseModel):
    image: str = Field(description="the image file, base64 encoded (a data: URL is accepted)")
    prompt: str | None = Field(None, max_length=500, description="the question; default: the one the model was trained with")
    max_new_tokens: int = Field(32, ge=1, le=512)


class PredictRequest(BaseModel):
    inputs: str | list[str]
    parameters: dict = {}


def _caption(images, prompt, max_new_tokens):
    try:
        decoded = [vlm_runtime.decode_image(i) for i in images]
    except vlm_runtime.ImageInputError as exc:
        raise HTTPException(400, str(exc))
    started = time.time()
    captions = vlm_runtime.caption_images(model, processor, decoded, prompt or PROMPT, min(max_new_tokens, MAX_NEW_TOKENS), MAX_BATCH)
    return captions, round(time.time() - started, 3)


@app.get("/health")
def health():
    return {"status": "ok", "uptime_seconds": round(time.time() - STARTED, 1)}


@app.get("/info")
def model_info():
    return {
        "architecture": type(model).__name__,
        "task": "image_captioning",
        "parameters": sum(p.numel() for p in model.parameters()),
        "prompt": PROMPT,
        "base_model": SUMMARY.get("base_model"),
        "metrics": SUMMARY.get("metrics"),
        "endpoints": ["/predict", "/caption"],
    }


@app.post("/caption")
def caption(req: CaptionRequest):
    captions, seconds = _caption([req.image], req.prompt, req.max_new_tokens)
    return {"caption": captions[0], "prompt": req.prompt or PROMPT, "seconds": seconds}


@app.post("/predict")
def predict(req: PredictRequest):
    images = [req.inputs] if isinstance(req.inputs, str) else req.inputs
    if not images or len(images) > MAX_BATCH:
        raise HTTPException(400, f"Send 1 to {MAX_BATCH} base64 images in 'inputs'")
    prompt = req.parameters.get("prompt")
    new = req.parameters.get("max_new_tokens", 32)
    if prompt is not None and not isinstance(prompt, str):
        raise HTTPException(400, "'prompt' must be text")
    if not isinstance(new, int) or isinstance(new, bool) or not 1 <= new <= 512:
        raise HTTPException(400, "'max_new_tokens' must be a whole number from 1 to 512")
    captions, seconds = _caption(images, prompt, new)
    return {"predictions": [{"caption": c} for c in captions], "seconds": seconds}
"""

VLM_DOCKERFILE = """FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install torch=={torch} torchvision=={torchvision} --index-url https://download.pytorch.org/whl/cpu \\
 && pip install transformers=={transformers} safetensors pillow fastapi==0.* "uvicorn[standard]"==0.*
WORKDIR /app
COPY server.py server_metrics.py vlm_runtime.py /app/
COPY model /app/model
RUN useradd --create-home --uid 10001 model
USER model
EXPOSE {port}
HEALTHCHECK --interval=10s --timeout=5s --start-period=90s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:{port}/health')"
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "{port}"]
"""
