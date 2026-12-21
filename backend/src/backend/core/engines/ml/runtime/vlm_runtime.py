"""Load and run a fine-tuned vision-language model (``task: image_captioning`` in ``training_summary.json``).

Standalone on purpose, like ``graph_runtime``: it imports only torch, transformers and Pillow, never ``backend``. The
deployment image copies this file next to its server, and the trainer, evaluation and batch inference import it, so
the question asked of the model, the chat template and the way an answer is cut from the generation are one piece of
code in training, scoring and serving.

A model folder is what ``train_vlm`` saves: the merged weights, the processor (``processor_config.json`` or
``preprocessor_config.json``) and ``training_summary.json``, which records the prompt the model was trained with.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
from pathlib import Path
from typing import Any, cast

DEFAULT_PROMPT = "Describe this image briefly."
SUMMARY_FILE = "training_summary.json"
PROCESSOR_FILES = ("processor_config.json", "preprocessor_config.json")
CAPTIONING_TASK = "image_captioning"
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # an uploaded image larger than this is refused before it is decoded
MAX_IMAGE_PIXELS = 25_000_000  # and so is one with more pixels (a decompression bomb)


class ImageInputError(ValueError):
    """An image that cannot be used: not base64, too large, or not a picture."""


def read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def is_vlm_model(path: str | Path) -> bool:
    """True for a folder saved by the VLM trainer (or any folder with a vision config and a processor)."""
    p = Path(path)
    if not (p / "config.json").is_file() or not any((p / f).is_file() for f in PROCESSOR_FILES):
        return False
    return read_json(p / SUMMARY_FILE).get("task") == CAPTIONING_TASK or "vision_config" in read_json(p / "config.json")


def trained_prompt(path: str | Path) -> str:
    """The prompt the model was fine-tuned with (the default one when the summary does not say)."""
    params = read_json(Path(path) / SUMMARY_FILE).get("params")
    prompt = params.get("prompt") if isinstance(params, dict) else None
    return prompt if isinstance(prompt, str) and prompt.strip() else DEFAULT_PROMPT


def chat_messages(prompt: str, caption: str | None = None) -> list[dict[str, Any]]:
    """The chat a pair is trained on: the user shows an image and asks ``prompt``; the assistant's answer is the caption
    (left out when asking for one)."""
    user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
    if caption is None:
        return [user]
    return [user, {"role": "assistant", "content": [{"type": "text", "text": caption}]}]


def load(path: str | Path, device: str | None = None) -> tuple[Any, Any]:
    """``(model, processor)`` of a model folder, in eval mode on ``device`` (cuda when available by default)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    target = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = cast("Any", AutoProcessor).from_pretrained(str(path))
    model = AutoModelForImageTextToText.from_pretrained(str(path)).to(target)
    model.eval()
    return model, processor


def decode_image(data: str | bytes) -> Any:
    """A PIL RGB image from base64 text (a ``data:image/...;base64,`` prefix is allowed) or raw bytes, refusing files
    over ``MAX_IMAGE_BYTES`` and pictures over ``MAX_IMAGE_PIXELS`` before they are decoded."""
    from PIL import Image, UnidentifiedImageError

    raw: bytes
    if isinstance(data, bytes):
        raw = data
    else:
        text = data.split(",", 1)[1] if data.startswith("data:") and "," in data else data
        if len(text) > MAX_IMAGE_BYTES * 4 // 3 + 4:
            raise ImageInputError(f"The image is over {MAX_IMAGE_BYTES // 2**20} MB")
        try:
            raw = base64.b64decode(text, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ImageInputError("The image is not valid base64") from exc
    if len(raw) > MAX_IMAGE_BYTES:
        raise ImageInputError(f"The image is over {MAX_IMAGE_BYTES // 2**20} MB")
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            too_large = probe.width * probe.height > MAX_IMAGE_PIXELS
        if too_large:
            raise ImageInputError(f"The image has more than {MAX_IMAGE_PIXELS // 10**6} million pixels")
        with Image.open(io.BytesIO(raw)) as img:
            return img.convert("RGB")
    except ImageInputError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageInputError("The file is not a readable image") from exc


def caption_images(
    model: Any, processor: Any, images: list[Any], prompt: str, max_new_tokens: int = 32, batch_size: int = 8
) -> list[str]:
    """One caption per image: greedy generation after ``prompt``, only the newly generated tokens decoded."""
    import torch

    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"  # generation continues from the right edge of each prompt
    text = processor.apply_chat_template(chat_messages(prompt), add_generation_prompt=True)
    device = next(model.parameters()).device
    out: list[str] = []
    for start in range(0, len(images), batch_size):
        chunk = images[start : start + batch_size]
        inputs = processor(images=chunk, text=[text] * len(chunk), return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        width = inputs["input_ids"].shape[1]
        out.extend(str(tokenizer.decode(g[width:], skip_special_tokens=True)).strip() for g in generated)
    return out
