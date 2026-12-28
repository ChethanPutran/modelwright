"""Server and Dockerfile templates for Hugging Face language models (text modality).

    POST /predict     {"inputs": str | [str], "parameters": {...}} (the contract every modality serves; the
                      parameters are those of the route below that matches the model)
    POST /generate    {"prompt", "max_new_tokens", "temperature", "top_p"} (causal models)
    POST /fill-mask   {"text"} with the tokenizer's mask token (masked models)

Source text of files copied into the image by `deploy.build_context`; this module is never imported by the server.
"""

SERVER_PY = r"""
import json, os, time
from pathlib import Path

import torch
import server_metrics
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/model"))
torch.set_num_threads(int(os.environ.get("NUM_THREADS", "2")))

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token or tok.unk_token
info_path = MODEL_DIR / "optimization.json"
info = json.loads(info_path.read_text()) if info_path.exists() else {}
if (MODEL_DIR / "prompt.json").is_file():  # a learned prompt or prefix in front of an unchanged model
    from prompt_runtime import load_prompt_model
    model = load_prompt_model(MODEL_DIR)
elif info.get("format") == "quantized_state_dict":
    # Rebuild the architecture, quantize the same layers, then load the int8 state dict without unpickling code.
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    masked = any(a.endswith("ForMaskedLM") for a in (cfg.architectures or []))
    model = (AutoModelForMaskedLM if masked else AutoModelForCausalLM).from_config(cfg)
    if info.get("conv1d_as_linear"):
        from transformers.pytorch_utils import Conv1D
        for module in list(model.modules()):
            for child_name, child in list(module.named_children()):
                if isinstance(child, Conv1D):
                    lin = torch.nn.Linear(child.weight.shape[0], child.weight.shape[1])
                    setattr(module, child_name, lin)
    model = torch.ao.quantization.quantize_dynamic(model, set(info.get("layers") or []), dtype=torch.qint8)
    model.load_state_dict(torch.load(MODEL_DIR / info["file"], weights_only=True, map_location="cpu"))
elif info.get("format") == "torch_module":  # older platform output (a pickled module)
    model = torch.load(MODEL_DIR / info["file"], weights_only=False, map_location="cpu")
else:
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    masked = any(a.endswith("ForMaskedLM") for a in (cfg.architectures or []))
    model = (AutoModelForMaskedLM if masked else AutoModelForCausalLM).from_pretrained(MODEL_DIR)
    if info.get("format") == "half_precision":
        model = model.float()
model.eval()
# GPU deployments set DEVICE=cuda (D26 §5.5). A dynamically quantized (int8) model only runs on the CPU.
DEVICE = os.environ.get("DEVICE", "cpu") if info.get("format") != "quantized_state_dict" else "cpu"
if DEVICE != "cpu":
    model.to(DEVICE)
MASKED = "MaskedLM" in type(model).__name__
STARTED = time.time()
summary_path = MODEL_DIR / "training_summary.json"
if not summary_path.exists():
    summary_path = MODEL_DIR / "source_training_summary.json"
SUMMARY = json.loads(summary_path.read_text()) if summary_path.exists() else {}

app = FastAPI(title="Modelwright model server")
server_metrics.install(app)  # request counters, GET /metrics and the rollout traffic split

# API keys, rate limits and the other serving policy are enforced by server_metrics (D26 §5), not here.


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 50
    temperature: float = 0.8
    top_p: float = 0.9
    repetition_penalty: float = 1.3


class FillMaskRequest(BaseModel):
    text: str
    top_k: int = 5


class PredictRequest(BaseModel):
    inputs: str | list[str]
    parameters: dict = {}


MAX_PREDICT_INPUTS = 16


@app.get("/health")
def health():
    return {"status": "ok", "uptime_seconds": round(time.time() - STARTED, 1)}


@app.get("/info")
def model_info():
    return {
        "architecture": type(model).__name__,
        "device": DEVICE,
        "objective": "masked" if MASKED else "causal",
        "parameters": sum(p.numel() for p in model.parameters()),
        "optimization": info or None,
        "base_model": SUMMARY.get("base_model"),
        "metrics": SUMMARY.get("metrics"),
        "endpoints": ["/predict", "/fill-mask"] if MASKED else ["/predict", "/generate"],
    }


@app.post("/generate")
def generate(req: GenerateRequest):
    if MASKED:
        raise HTTPException(400, "This is a masked language model; use /fill-mask")
    enc = tok(req.prompt, return_tensors="pt").to(DEVICE)
    t = time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=min(req.max_new_tokens, 512), do_sample=req.temperature > 0,
                             temperature=max(req.temperature, 1e-3), top_p=req.top_p,
                             repetition_penalty=req.repetition_penalty, no_repeat_ngram_size=3,
                             pad_token_id=tok.pad_token_id)
    out = out.cpu()
    new = out[0][enc["input_ids"].shape[1]:]
    return {"prompt": req.prompt, "completion": tok.decode(new, skip_special_tokens=True),
            "text": tok.decode(out[0], skip_special_tokens=True), "tokens": int(new.shape[0]),
            "seconds": round(time.time() - t, 3)}


@app.post("/fill-mask")
def fill_mask(req: FillMaskRequest):
    if not MASKED:
        raise HTTPException(400, "This is a causal language model; use /generate")
    if tok.mask_token not in req.text:
        raise HTTPException(400, f"Put {tok.mask_token} in the text")
    enc = tok(req.text, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        logits = model(**enc).logits.cpu()
    pos = (enc["input_ids"][0].cpu() == tok.mask_token_id).nonzero()[0, 0]
    top = logits[0, pos].softmax(-1).topk(req.top_k)
    return {"predictions": [{"token": tok.decode([int(i)]).strip(), "score": round(float(s), 4)}
                            for s, i in zip(top.values, top.indices)]}


@app.post("/predict")
def predict(req: PredictRequest):
    texts = [req.inputs] if isinstance(req.inputs, str) else req.inputs
    if not texts or len(texts) > MAX_PREDICT_INPUTS:
        raise HTTPException(400, f"Send 1 to {MAX_PREDICT_INPUTS} texts in 'inputs'")
    if MASKED:
        return {"predictions": [fill_mask(FillMaskRequest(text=t, **req.parameters))["predictions"] for t in texts]}
    return {"predictions": [generate(GenerateRequest(prompt=t, **req.parameters)) for t in texts]}
"""

DOCKERFILE = """FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install torch=={torch}{torch_index} \\
 && pip install transformers=={transformers} safetensors fastapi==0.* "uvicorn[standard]"==0.*
WORKDIR /app
COPY server.py server_metrics.py{extra_files} /app/
COPY model /app/model
RUN useradd --create-home --uid 10001 model
USER model
EXPOSE {port}
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:{port}/health')"
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "{port}"]
"""
