"""The routes of a Model Studio graph model (tabular, image, text, language models).

    POST /predict     {"inputs": [rows]} or {"images": [base64]}; a model trained on audio spectrograms also takes
                      {"audio": [base64 WAV]}, and one trained on video frames {"clips": [[base64 frame, ...]]}
                      (one prediction per clip); a clip model (3D components) takes only "clips"; a text classifier
                      takes {"texts": [str]}
    POST /generate    causal graph language models: {"prompt", "max_new_tokens", "temperature" (0 = greedy),
                      "top_k" (0 = all), "seed"}

``graph_runtime.py`` (the same preprocessing as evaluation) and ``input_stats.py`` (the training input reference's
bins and features) are beside it in the image, and ``audio_mel.py`` (the featurize stage's spectrogram code) for a
model trained on audio clips.
"""

from __future__ import annotations

import base64
import binascii
import io
import os
import time
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

try:
    import graph_runtime  # in a model image
    import input_stats
    import serving_app
except ImportError:
    from backend.core.engines.ml.runtime import graph_runtime, input_stats, serving_app

MAX_ROWS = int(os.environ.get("MAX_ROWS", "1024"))
MAX_IMAGES = int(os.environ.get("MAX_IMAGES", "64"))  # also the most frames over all clips of one request
MAX_VIDEO_CLIPS = int(os.environ.get("MAX_VIDEO_CLIPS", "8"))  # clips per request to a clip (3D) model
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "512"))  # frames over all clips of a request to a clip model
MAX_CLIPS = int(os.environ.get("MAX_CLIPS", "16"))
MAX_TEXTS = int(os.environ.get("MAX_TEXTS", "256"))
MAX_TEXT_CHARS = int(os.environ.get("MAX_TEXT_CHARS", "20000"))  # per text, and for a /generate prompt
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "512"))


class PredictRequest(BaseModel):
    inputs: list[Any] = Field(default_factory=list, description="table rows: objects keyed by feature, or lists")
    images: list[str] = Field(default_factory=list, description="base64-encoded image files")
    audio: list[str] = Field(default_factory=list, description="base64-encoded WAV clips (models trained on audio)")
    clips: list[list[str]] = Field(default_factory=list, description="video clips as lists of base64 frames")
    texts: list[str] = Field(default_factory=list, description="texts (models trained on a text column)")
    records: list[dict[str, Any]] = Field(
        default_factory=list,
        description="records keyed by field (models trained with the records program); image fields in base64",
    )
    top_k: int = Field(3, ge=1, le=20)


class GenerateRequest(BaseModel):
    prompt: str = Field("", max_length=MAX_TEXT_CHARS)
    record: dict[str, Any] | None = Field(
        None,
        description="an encoder-decoder's sources by field (GET /info lists them); a picture or a WAV file in base64, a clip as a list of base64 frames",
    )
    max_new_tokens: int = Field(40, ge=1, le=MAX_NEW_TOKENS)
    temperature: float = Field(1.0, ge=0.0, le=5.0, description="0 = greedy")
    top_k: int = Field(0, ge=0, description="sample from the k likeliest tokens (0 = all)")
    seed: int | None = Field(None, description="fixes the sampling")


class _Graph:
    """The loaded model and what its requests are read with."""

    def __init__(self, model_dir: Path) -> None:
        torch.set_num_threads(int(os.environ.get("NUM_THREADS", "2")))
        # GPU deployments set DEVICE=cuda (D26 §5.5); an ONNX or int8 model stays on the CPU (deploy refuses a GPU).
        self.gm = graph_runtime.load(model_dir).to(os.environ.get("DEVICE", "cpu"))
        self.audio = self.gm.spec.get("audio") or {}  # spectrogram settings of a model trained on audio clips
        self.input_errors: tuple[type[Exception], ...] = (
            graph_runtime.GraphInputError,
            binascii.Error,
            UnidentifiedImageError,
        )
        self.mel: Any = None
        if self.audio or any(i.get("encoding") == graph_runtime.SOUND for i in self.gm.spec.get("inputs") or []):
            try:
                import audio_mel
            except ImportError:
                from backend.core.engines.ml.modalities.audio import mel as audio_mel  # in the platform's tests
            self.mel = audio_mel
            self.input_errors += (audio_mel.AudioError,)
        self.trained = graph_runtime.training_metrics(model_dir)
        # Input statistics against the training reference (input_reference.json), for drift; none for older models.
        self.inputs = input_stats.Recorder.load(model_dir)

    def info(self) -> dict[str, Any]:
        gm = self.gm
        return {
            "model_format": graph_runtime.FORMAT,
            "task": gm.task,
            "device": gm.device,
            "input": gm.kind,
            "features": gm.spec.get("features") or None,
            "image_size": gm.spec.get("image_size") or None,
            "audio": self.audio or None,
            "video": gm.spec.get("video") or None,
            "classes": gm.classes or None,
            "parameters": gm.parameters(),
            "optimization": gm.info or None,
            "metrics": self.trained.get("metrics"),
            "endpoints": self.endpoints(),
            "block_size": gm.spec.get("block_size") or gm.spec.get("target_length"),
            # records models: each input's field and encoding (values, text, or a base64 image)
            "fields": [{k: i[k] for k in ("field", "name", "encoding", "shape")} for i in gm.spec.get("inputs") or []]
            or None,
        }

    def endpoints(self) -> list[str]:
        if self.gm.kind in ("language_model", graph_runtime.SEQ2SEQ_KIND):
            return ["/generate"]
        if self.gm.kind == "masked_language_model":
            return []
        return ["/predict"]

    def clip_images(self, clips: list[str]) -> list[Any]:
        """WAV clips as the spectrogram images the model was trained on (the featurize stage's settings)."""
        if not self.audio:
            raise HTTPException(400, "This model was not trained on audio clips; send 'images' or 'inputs'")
        if len(clips) > MAX_CLIPS:
            raise HTTPException(400, f"Send 1 to {MAX_CLIPS} base64 WAV clips in 'audio'")
        out = []
        for i, b in enumerate(clips):
            pixels = self.mel.clip_image(
                io.BytesIO(base64.b64decode(b, validate=True)),
                int(self.audio["sample_rate"]),
                float(self.audio["clip_seconds"]),
                int(self.audio["n_mels"]),
                name=f"clip {i + 1}",
            )
            out.append(Image.fromarray(pixels))
        return out

    def open_value(self, value: Any, frames: int = 0, sound: Any = None) -> Any:
        """A record's picture, the frames of its clip, or its WAV recording."""
        if sound:
            return self.mel.sound_array(*self.mel.read_wav(io.BytesIO(base64.b64decode(value, validate=True))), sound)
        if not frames:
            return _decode([value])[0]
        if not isinstance(value, list) or len(value) > MAX_FRAMES:
            raise graph_runtime.GraphInputError(f"send a clip as a list of at most {MAX_FRAMES} base64 frames")
        return _decode(value)

    def observe_images(self, x: Any, sizes: list[tuple[int, int]] | None = None) -> None:
        if self.inputs is not None:
            features = input_stats.image_features(x) if sizes is None else input_stats.image_features(x, sizes)
            self.inputs.observe(features, input_stats.image_vectors(x))

    def clip_predictions(self, clips: list[list[str]], top_k: int) -> list[Any]:
        """One prediction per clip of a frame model: the mean of its frames' class probabilities, as evaluation
        would vote."""
        gm = self.gm
        if not gm.spec.get("video") or gm.task != "classification":
            raise HTTPException(400, "This model was not trained on video frames; send 'images'")
        frames = sum(len(c) for c in clips)
        if any(not c for c in clips) or frames > MAX_IMAGES:
            raise HTTPException(400, f"Send clips of 1 or more frames, {MAX_IMAGES} frames in all")
        images = [img for clip in clips for img in _decode(clip)]
        x = gm.image_array(images)
        probs = gm.forward(x).softmax(dim=-1)
        self.observe_images(x, [img.size for img in images])
        means, start = [], 0
        for clip in clips:
            means.append(probs[start : start + len(clip)].mean(dim=0))
            start += len(clip)
        return list(gm.predictions(torch.stack(means).clamp_min(1e-12).log(), top_k))

    def generate(self, req: GenerateRequest) -> dict[str, Any]:
        gm, started = self.gm, time.time()
        if gm.kind == graph_runtime.SEQ2SEQ_KIND:  # encoder-decoder, decoded greedily
            if req.record is None and gm.text_source is None:
                raise HTTPException(400, "Send this model's sources in 'record'; GET /info lists their fields")
            record = req.record if req.record is not None else {gm.text_source["field"]: req.prompt}
            try:
                [out] = gm.answer([record], self.open_value, req.max_new_tokens)
            except (graph_runtime.GraphInputError, ValueError, TypeError) as exc:
                raise HTTPException(400, str(exc)) from exc
            return {
                "prompt": req.prompt,
                "completion": out["output"],
                "text": out["output"],
                "tokens": out["tokens"],
                "decoding": "greedy",
                "seconds": round(time.time() - started, 3),
            }
        if gm.kind != "language_model":
            raise HTTPException(400, "This model does not generate text; see GET /info for its endpoints")
        out = gm.generate(req.prompt, req.max_new_tokens, req.temperature, req.top_k, req.seed)
        return {**out, "seconds": round(time.time() - started, 3)}

    def predictions(self, req: PredictRequest) -> list[Any]:
        gm: Any = self.gm
        if gm.kind in (*graph_runtime.LM_KINDS, graph_runtime.SEQ2SEQ_KIND):
            raise HTTPException(400, "A language model has no /predict; see GET /info for its endpoints")
        if gm.kind == graph_runtime.RECORDS_KIND:  # several named inputs, each read from a field
            if not req.records or len(req.records) > MAX_ROWS:
                raise HTTPException(400, f"Send 1 to {MAX_ROWS} records in 'records'; GET /info lists their fields")
            if len(req.records) > MAX_IMAGES and any(i["encoding"] == graph_runtime.IMAGE for i in gm.spec["inputs"]):
                raise HTTPException(400, f"Send at most {MAX_IMAGES} records to a model that takes images")
            return list(gm.predict_records(req.records, req.top_k, open_image=self.open_value))
        if gm.kind == graph_runtime.TEXT_KIND:
            if not req.texts or len(req.texts) > MAX_TEXTS or any(len(t) > MAX_TEXT_CHARS for t in req.texts):
                raise HTTPException(
                    400, f"Send 1 to {MAX_TEXTS} texts of at most {MAX_TEXT_CHARS} characters in 'texts'"
                )
            return list(gm.predict_texts(req.texts, req.top_k))
        if gm.kind == "video_clips":  # a clip model (3D components): T evenly spaced frames of each clip
            if not req.clips or len(req.clips) > MAX_VIDEO_CLIPS or sum(len(c) for c in req.clips) > MAX_FRAMES:
                raise HTTPException(
                    400, f"Send 1 to {MAX_VIDEO_CLIPS} clips in 'clips', {MAX_FRAMES} base64 frames in all"
                )
            x = gm.clip_array([_decode(c) for c in req.clips])
            preds = gm.predictions(gm.forward(x), req.top_k)
            self.observe_images(x)
            return list(preds)
        if gm.kind == "image_folder" and req.clips:
            return self.clip_predictions(req.clips, req.top_k)
        if gm.kind == "image_folder":
            if req.audio:
                images = self.clip_images(req.audio)
            elif not req.images or len(req.images) > MAX_IMAGES:
                hint = f" or 1 to {MAX_CLIPS} base64 WAV clips in 'audio'" if self.audio else ""
                raise HTTPException(400, f"Send 1 to {MAX_IMAGES} base64 images in 'images'{hint}")
            else:
                images = _decode(req.images)
            x = gm.image_array(images)
            preds = gm.predictions(gm.forward(x), req.top_k)
            self.observe_images(x, [img.size for img in images])
            return list(preds)
        if not req.inputs or len(req.inputs) > MAX_ROWS:
            raise HTTPException(400, f"Send 1 to {MAX_ROWS} rows in 'inputs'")
        x = gm.tabular_array(req.inputs)
        preds = gm.predictions(gm.forward(x), req.top_k)
        if self.inputs is not None:
            self.inputs.observe(input_stats.tabular_features(x, gm.spec.get("features") or []), x)
        return list(preds)


def _decode(blobs: list[str]) -> list[Any]:
    """Pictures from base64; a blob PIL cannot read is named by its place, not by PIL's repr of the buffer."""
    out = []
    for i, b in enumerate(blobs):
        try:
            out.append(Image.open(io.BytesIO(base64.b64decode(b, validate=True))))
        except UnidentifiedImageError:
            raise graph_runtime.GraphInputError(
                f"image {i + 1} is not a picture this server can read; send PNG or JPEG bytes, base64-encoded"
            ) from None
    return out


def create_app(model_dir: Path, metrics: Any) -> FastAPI:
    served = _Graph(model_dir)
    app: FastAPI = serving_app.create_app("Modelwright graph model server", metrics, served.info, served.inputs)

    @app.post("/generate")
    def generate(req: GenerateRequest) -> dict[str, Any]:
        return served.generate(req)

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict[str, Any]:
        try:
            preds = served.predictions(req)
        except served.input_errors as exc:
            raise HTTPException(400, str(exc)) from exc
        metrics.METRICS.count_classes([p["label"] for p in preds if isinstance(p, dict) and "label" in p])
        return {"predictions": preds}

    return app
