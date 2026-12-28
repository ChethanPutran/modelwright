"""Server and Dockerfile templates for Model Studio graph models (tabular, image, text, language models).

    POST /predict     {"inputs": [rows]} or {"images": [base64]}; a model trained on audio spectrograms also takes
                      {"audio": [base64 WAV]}, and one trained on video frames {"clips": [[base64 frame, ...]]}
                      (one prediction per clip); a clip model (3D components) takes only "clips"; a text classifier
                      takes {"texts": [str]}
    POST /generate    causal graph language models: {"prompt", "max_new_tokens", "temperature" (0 = greedy),
                      "top_k" (0 = all), "seed"}

Source text of files copied into the image by `deploy.build_context`; this module is never imported by the server.
"""

# Server for a Model Studio graph model; graph_runtime.py (same preprocessing as evaluation) and input_stats.py (the
# training input reference's bins and features) are copied next to it, and audio_mel.py (the featurize stage's
# spectrogram code) for a model trained on audio clips.
GRAPH_SERVER_PY = r"""
import base64, binascii, io, os, time
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

import graph_runtime
import input_stats
import server_metrics

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/model"))
MAX_ROWS = int(os.environ.get("MAX_ROWS", "1024"))
MAX_IMAGES = int(os.environ.get("MAX_IMAGES", "64"))  # also the most frames over all clips of one request
MAX_VIDEO_CLIPS = int(os.environ.get("MAX_VIDEO_CLIPS", "8"))  # clips per request to a clip (3D) model
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "512"))  # frames over all clips of a request to a clip model
MAX_CLIPS = int(os.environ.get("MAX_CLIPS", "16"))
MAX_TEXTS = int(os.environ.get("MAX_TEXTS", "256"))
MAX_TEXT_CHARS = int(os.environ.get("MAX_TEXT_CHARS", "20000"))  # per text, and for a /generate prompt
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "512"))
torch.set_num_threads(int(os.environ.get("NUM_THREADS", "2")))

# GPU deployments set DEVICE=cuda (D26 §5.5); an ONNX or int8 model stays on the CPU (deploy refuses a GPU for it).
gm = graph_runtime.load(MODEL_DIR).to(os.environ.get("DEVICE", "cpu"))
AUDIO = gm.spec.get("audio") or {}  # spectrogram settings of a model trained on audio clips
INPUT_ERRORS = (graph_runtime.GraphInputError, binascii.Error, UnidentifiedImageError)
if AUDIO or any(i.get("encoding") == graph_runtime.SOUND for i in gm.spec.get("inputs") or []):
    import audio_mel

    INPUT_ERRORS += (audio_mel.AudioError,)
TRAINED = graph_runtime.training_metrics(MODEL_DIR)
STARTED = time.time()
app = FastAPI(title="Modelwright graph model server")
server_metrics.install(app)  # request counters, GET /metrics and the rollout traffic split
# Input statistics against the training reference (input_reference.json), for drift; none for older models.
INPUTS = input_stats.Recorder.load(MODEL_DIR)
if INPUTS is not None:
    server_metrics.METRICS.add_section(INPUTS.snapshot)

# API keys, rate limits and the other serving policy are enforced by server_metrics (D26 §5), not here.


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
        None, description="an encoder-decoder's sources by field (GET /info lists them); a picture or a WAV file in base64, a clip as a list of base64 frames"
    )
    max_new_tokens: int = Field(40, ge=1, le=MAX_NEW_TOKENS)
    temperature: float = Field(1.0, ge=0.0, le=5.0, description="0 = greedy")
    top_k: int = Field(0, ge=0, description="sample from the k likeliest tokens (0 = all)")
    seed: int | None = Field(None, description="fixes the sampling")


def _endpoints():
    if gm.kind in ("language_model", graph_runtime.SEQ2SEQ_KIND):
        return ["/generate"]
    if gm.kind == "masked_language_model":
        return []
    return ["/predict"]


@app.get("/health")
def health():
    return {"status": "ok", "uptime_seconds": round(time.time() - STARTED, 1)}


@app.get("/info")
def model_info():
    return {
        "model_format": graph_runtime.FORMAT,
        "task": gm.task,
        "device": gm.device,
        "input": gm.kind,
        "features": gm.spec.get("features") or None,
        "image_size": gm.spec.get("image_size") or None,
        "audio": AUDIO or None,
        "video": gm.spec.get("video") or None,
        "classes": gm.classes or None,
        "parameters": gm.parameters(),
        "optimization": gm.info or None,
        "metrics": TRAINED.get("metrics"),
        "endpoints": _endpoints(),
        "block_size": gm.spec.get("block_size") or gm.spec.get("target_length"),
        # records models: each input's field and encoding (values, text, or a base64 image)
        "fields": [{k: i[k] for k in ("field", "name", "encoding", "shape")} for i in gm.spec.get("inputs") or []] or None,
    }


# WAV clips as the spectrogram images the model was trained on (the featurize stage's settings).
def clip_images(clips):
    if not AUDIO:
        raise HTTPException(400, "This model was not trained on audio clips; send 'images' or 'inputs'")
    if len(clips) > MAX_CLIPS:
        raise HTTPException(400, f"Send 1 to {MAX_CLIPS} base64 WAV clips in 'audio'")
    out = []
    for i, b in enumerate(clips):
        pixels = audio_mel.clip_image(
            io.BytesIO(base64.b64decode(b, validate=True)),
            int(AUDIO["sample_rate"]), float(AUDIO["clip_seconds"]), int(AUDIO["n_mels"]), name=f"clip {i + 1}",
        )
        out.append(Image.fromarray(pixels))
    return out


# Pictures from base64; a blob PIL cannot read is named by its place, not by PIL's repr of the buffer.
def _open(value, frames=0, sound=None):  # a record's picture, the frames of its clip, or its WAV recording
    if sound:
        return audio_mel.sound_array(*audio_mel.read_wav(io.BytesIO(base64.b64decode(value, validate=True))), sound)
    if not frames:
        return _decode([value])[0]
    if not isinstance(value, list) or len(value) > MAX_FRAMES:
        raise graph_runtime.GraphInputError(f"send a clip as a list of at most {MAX_FRAMES} base64 frames")
    return _decode(value)


def _decode(blobs):
    out = []
    for i, b in enumerate(blobs):
        try:
            out.append(Image.open(io.BytesIO(base64.b64decode(b, validate=True))))
        except UnidentifiedImageError:
            raise graph_runtime.GraphInputError(
                f"image {i + 1} is not a picture this server can read; send PNG or JPEG bytes, base64-encoded"
            ) from None
    return out


# One prediction per clip of a frame model: the mean of its frames' class probabilities, as evaluation would vote.
def clip_predictions(clips, top_k):
    if not gm.spec.get("video") or gm.task != "classification":
        raise HTTPException(400, "This model was not trained on video frames; send 'images'")
    frames = sum(len(c) for c in clips)
    if any(not c for c in clips) or frames > MAX_IMAGES:
        raise HTTPException(400, f"Send clips of 1 or more frames, {MAX_IMAGES} frames in all")
    images = [img for clip in clips for img in _decode(clip)]
    x = gm.image_array(images)
    probs = gm.forward(x).softmax(dim=-1)
    if INPUTS is not None:
        INPUTS.observe(input_stats.image_features(x, [img.size for img in images]), input_stats.image_vectors(x))
    means, start = [], 0
    for clip in clips:
        means.append(probs[start : start + len(clip)].mean(dim=0))
        start += len(clip)
    return gm.predictions(torch.stack(means).clamp_min(1e-12).log(), top_k)


@app.post("/generate")
def generate(req: GenerateRequest):
    started = time.time()
    if gm.kind == graph_runtime.SEQ2SEQ_KIND:  # encoder-decoder, decoded greedily
        if req.record is None and gm.text_source is None:
            raise HTTPException(400, "Send this model's sources in 'record'; GET /info lists their fields")
        record = req.record if req.record is not None else {gm.text_source["field"]: req.prompt}
        try:
            [out] = gm.answer([record], _open, req.max_new_tokens)
        except (graph_runtime.GraphInputError, ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"prompt": req.prompt, "completion": out["output"], "text": out["output"], "tokens": out["tokens"],
                "decoding": "greedy", "seconds": round(time.time() - started, 3)}
    if gm.kind != "language_model":
        raise HTTPException(400, "This model does not generate text; see GET /info for its endpoints")
    out = gm.generate(req.prompt, req.max_new_tokens, req.temperature, req.top_k, req.seed)
    return {**out, "seconds": round(time.time() - started, 3)}


@app.post("/predict")
def predict(req: PredictRequest):
    try:
        if gm.kind in (*graph_runtime.LM_KINDS, graph_runtime.SEQ2SEQ_KIND):
            raise HTTPException(400, "A language model has no /predict; see GET /info for its endpoints")
        if gm.kind == graph_runtime.RECORDS_KIND:  # several named inputs, each read from a field
            if not req.records or len(req.records) > MAX_ROWS:
                raise HTTPException(400, f"Send 1 to {MAX_ROWS} records in 'records'; GET /info lists their fields")
            if len(req.records) > MAX_IMAGES and any(i["encoding"] == graph_runtime.IMAGE for i in gm.spec["inputs"]):
                raise HTTPException(400, f"Send at most {MAX_IMAGES} records to a model that takes images")
            preds = gm.predict_records(req.records, req.top_k, open_image=_open)
        elif gm.kind == graph_runtime.TEXT_KIND:
            if not req.texts or len(req.texts) > MAX_TEXTS or any(len(t) > MAX_TEXT_CHARS for t in req.texts):
                raise HTTPException(400, f"Send 1 to {MAX_TEXTS} texts of at most {MAX_TEXT_CHARS} characters in 'texts'")
            preds = gm.predict_texts(req.texts, req.top_k)
        elif gm.kind == "video_clips":  # a clip model (3D components): T evenly spaced frames of each clip
            if not req.clips or len(req.clips) > MAX_VIDEO_CLIPS or sum(len(c) for c in req.clips) > MAX_FRAMES:
                raise HTTPException(
                    400, f"Send 1 to {MAX_VIDEO_CLIPS} clips in 'clips', {MAX_FRAMES} base64 frames in all"
                )
            x = gm.clip_array([_decode(c) for c in req.clips])
            preds = gm.predictions(gm.forward(x), req.top_k)
            if INPUTS is not None:
                INPUTS.observe(input_stats.image_features(x), input_stats.image_vectors(x))
        elif gm.kind == "image_folder" and req.clips:
            preds = clip_predictions(req.clips, req.top_k)
        elif gm.kind == "image_folder":
            if req.audio:
                images = clip_images(req.audio)
            elif not req.images or len(req.images) > MAX_IMAGES:
                hint = f" or 1 to {MAX_CLIPS} base64 WAV clips in 'audio'" if AUDIO else ""
                raise HTTPException(400, f"Send 1 to {MAX_IMAGES} base64 images in 'images'{hint}")
            else:
                images = _decode(req.images)
            x = gm.image_array(images)
            preds = gm.predictions(gm.forward(x), req.top_k)
            if INPUTS is not None:
                INPUTS.observe(input_stats.image_features(x, [img.size for img in images]), input_stats.image_vectors(x))
        else:
            if not req.inputs or len(req.inputs) > MAX_ROWS:
                raise HTTPException(400, f"Send 1 to {MAX_ROWS} rows in 'inputs'")
            x = gm.tabular_array(req.inputs)
            preds = gm.predictions(gm.forward(x), req.top_k)
            if INPUTS is not None:
                INPUTS.observe(input_stats.tabular_features(x, gm.spec.get("features") or []), x)
    except INPUT_ERRORS as exc:
        raise HTTPException(400, str(exc)) from exc
    server_metrics.METRICS.count_classes([p["label"] for p in preds if isinstance(p, dict) and "label" in p])
    return {"predictions": preds}
"""

GRAPH_DOCKERFILE = """FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install torch=={torch}{torch_index} \\
 && pip install numpy safetensors pillow fastapi==0.* "uvicorn[standard]"==0.*{extra_packages}
WORKDIR /app
COPY graph_runtime.py input_stats.py server.py server_metrics.py{extra_files} /app/
COPY model /app/model
RUN useradd --create-home --uid 10001 model
USER model
EXPOSE {port}
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:{port}/health')"
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "{port}"]
"""
