"""The routes of a Hugging Face language model: full, int8, half precision or with a learned prompt.

POST /predict     {"inputs": str | [str], "parameters": {...}} (the contract every modality serves; the
                  parameters are those of the route below that matches the model)
POST /generate    {"prompt", "max_new_tokens", "temperature", "top_p"} (causal models)
POST /fill-mask   {"text"} with the tokenizer's mask token (masked models)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer

try:
    import serving_app  # in a model image
    from language_runtime import load_language_model
except ImportError:
    from backend.core.engines.ml.runtime import serving_app
    from backend.core.engines.ml.runtime.language_runtime import load_language_model

MAX_PREDICT_INPUTS = 16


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
    parameters: dict[str, Any] = {}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def create_app(model_dir: Path, metrics: Any) -> FastAPI:
    torch.set_num_threads(int(os.environ.get("NUM_THREADS", "2")))
    tok: Any = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    info = _read(model_dir / "optimization.json")
    model = load_language_model(model_dir, info)
    model.eval()
    # GPU deployments set DEVICE=cuda (D26 §5.5). A dynamically quantized (int8) model only runs on the CPU.
    device = os.environ.get("DEVICE", "cpu") if info.get("format") != "quantized_state_dict" else "cpu"
    if device != "cpu":
        model.to(device)
    masked = "MaskedLM" in type(model).__name__
    summary = _read(model_dir / "training_summary.json") or _read(model_dir / "source_training_summary.json")

    def model_info() -> dict[str, Any]:
        return {
            "architecture": type(model).__name__,
            "device": device,
            "objective": "masked" if masked else "causal",
            "parameters": sum(p.numel() for p in model.parameters()),
            "optimization": info or None,
            "base_model": summary.get("base_model"),
            "metrics": summary.get("metrics"),
            "endpoints": ["/predict", "/fill-mask"] if masked else ["/predict", "/generate"],
        }

    app: FastAPI = serving_app.create_app("Modelwright model server", metrics, model_info)

    @app.post("/generate")
    def generate(req: GenerateRequest) -> dict[str, Any]:
        if masked:
            raise HTTPException(400, "This is a masked language model; use /fill-mask")
        encoded = tok(req.prompt, return_tensors="pt").to(device)
        started = time.time()
        with torch.no_grad():
            out = model.generate(
                **encoded,
                max_new_tokens=min(req.max_new_tokens, 512),
                do_sample=req.temperature > 0,
                temperature=max(req.temperature, 1e-3),
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
                no_repeat_ngram_size=3,
                pad_token_id=tok.pad_token_id,
            )
        out = out.cpu()
        new = out[0][encoded["input_ids"].shape[1] :]
        return {
            "prompt": req.prompt,
            "completion": tok.decode(new, skip_special_tokens=True),
            "text": tok.decode(out[0], skip_special_tokens=True),
            "tokens": int(new.shape[0]),
            "seconds": round(time.time() - started, 3),
        }

    @app.post("/fill-mask")
    def fill_mask(req: FillMaskRequest) -> dict[str, Any]:
        if not masked:
            raise HTTPException(400, "This is a causal language model; use /generate")
        if tok.mask_token not in req.text:
            raise HTTPException(400, f"Put {tok.mask_token} in the text")
        encoded = tok(req.text, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**encoded).logits.cpu()
        position = (encoded["input_ids"][0].cpu() == tok.mask_token_id).nonzero()[0, 0]
        top = logits[0, position].softmax(-1).topk(req.top_k)
        return {
            "predictions": [
                {"token": tok.decode([int(i)]).strip(), "score": round(float(s), 4)}
                for s, i in zip(top.values, top.indices, strict=True)
            ]
        }

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict[str, Any]:
        texts = [req.inputs] if isinstance(req.inputs, str) else req.inputs
        if not texts or len(texts) > MAX_PREDICT_INPUTS:
            raise HTTPException(400, f"Send 1 to {MAX_PREDICT_INPUTS} texts in 'inputs'")
        if masked:
            return {"predictions": [fill_mask(FillMaskRequest(text=t, **req.parameters))["predictions"] for t in texts]}
        return {"predictions": [generate(GenerateRequest(prompt=t, **req.parameters)) for t in texts]}

    return app
