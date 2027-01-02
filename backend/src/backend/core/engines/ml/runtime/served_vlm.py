"""The routes of a fine-tuned vision-language model (image captioning, D24 §6).

    POST /caption   {"image": base64, "prompt": str | null, "max_new_tokens": int}  -> {"caption": ...}
    POST /predict   {"inputs": base64 | [base64], "parameters": {"prompt", "max_new_tokens"}}
                    (the contract every modality serves) -> {"predictions": [{"caption": ...}]}

Images are refused before decoding when over 10 MB or 25 million pixels (``vlm_runtime.decode_image``); the prompt
defaults to the one the model was fine-tuned with.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:
    import serving_app  # in a model image
    import vlm_runtime
except ImportError:
    from backend.core.engines.ml.runtime import serving_app, vlm_runtime

MOST_ASKED = 512  # the most new tokens a request may ask for; MAX_NEW_TOKENS caps what is made


class CaptionRequest(BaseModel):
    image: str = Field(description="the image file, base64 encoded (a data: URL is accepted)")
    prompt: str | None = Field(
        None, max_length=500, description="the question; default: the one the model was trained with"
    )
    max_new_tokens: int = Field(32, ge=1, le=MOST_ASKED)


class PredictRequest(BaseModel):
    inputs: str | list[str]
    parameters: dict[str, Any] = {}


def create_app(model_dir: Path, metrics: Any) -> FastAPI:
    most_images = int(os.environ.get("MAX_IMAGES", "8"))
    most_tokens = int(os.environ.get("MAX_NEW_TOKENS", "128"))
    torch.set_num_threads(int(os.environ.get("NUM_THREADS", "2")))
    # GPU deployments set DEVICE=cuda (D26 §5.5).
    model, processor = vlm_runtime.load(model_dir, device=os.environ.get("DEVICE", "cpu"))
    trained_prompt = vlm_runtime.trained_prompt(model_dir)
    summary = vlm_runtime.read_json(model_dir / vlm_runtime.SUMMARY_FILE)

    def model_info() -> dict[str, Any]:
        return {
            "architecture": type(model).__name__,
            "device": str(model.device),
            "task": "image_captioning",
            "parameters": sum(p.numel() for p in model.parameters()),
            "prompt": trained_prompt,
            "base_model": summary.get("base_model"),
            "metrics": summary.get("metrics"),
            "endpoints": ["/predict", "/caption"],
        }

    app: FastAPI = serving_app.create_app("Modelwright captioning server", metrics, model_info)

    def captioned(images: list[str], prompt: str | None, max_new_tokens: int) -> tuple[list[str], float]:
        try:
            decoded = [vlm_runtime.decode_image(i) for i in images]
        except vlm_runtime.ImageInputError as exc:
            raise HTTPException(400, str(exc)) from exc
        started = time.time()
        captions = vlm_runtime.caption_images(
            model, processor, decoded, prompt or trained_prompt, min(max_new_tokens, most_tokens), most_images
        )
        return captions, round(time.time() - started, 3)

    @app.post("/caption")
    def caption(req: CaptionRequest) -> dict[str, Any]:
        captions, seconds = captioned([req.image], req.prompt, req.max_new_tokens)
        return {"caption": captions[0], "prompt": req.prompt or trained_prompt, "seconds": seconds}

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict[str, Any]:
        images = [req.inputs] if isinstance(req.inputs, str) else req.inputs
        if not images or len(images) > most_images:
            raise HTTPException(400, f"Send 1 to {most_images} base64 images in 'inputs'")
        prompt = req.parameters.get("prompt")
        new = req.parameters.get("max_new_tokens", 32)
        if prompt is not None and not isinstance(prompt, str):
            raise HTTPException(400, "'prompt' must be text")
        if not isinstance(new, int) or isinstance(new, bool) or not 1 <= new <= MOST_ASKED:
            raise HTTPException(400, "'max_new_tokens' must be a whole number from 1 to 512")
        captions, seconds = captioned(images, prompt, new)
        return {"predictions": [{"caption": c} for c in captions], "seconds": seconds}

    return app
