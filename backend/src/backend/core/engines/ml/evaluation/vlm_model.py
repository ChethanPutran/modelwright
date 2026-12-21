"""Score a fine-tuned vision-language model on an image-text dataset (D24 §6).

The held-out pairs are the ``test`` split, else ``validation``, else a sample of ``train`` (said in the result). Every
image gets one greedy caption, scored against all its reference captions with BLEU-4 and CIDEr
(``captioning.py``); the teacher-forced caption loss and its perplexity come from the same pairs the trainer's
validation uses. ``samples`` lists images with their references and prediction, wrong ones first.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.evaluation.captioning import bleu, cider, tokens
from backend.core.engines.ml.modalities.image_text.data import Pair, read_pairs
from backend.core.engines.ml.modalities.image_text.trainer import PairBatcher
from backend.core.engines.ml.runtime import vlm_runtime

SPLITS = ("test", "validation", "train")
MAX_SAMPLES_SHOWN = 25


def _pick_split(dataset: Path) -> tuple[str, list[Pair]]:
    for split in SPLITS:
        try:
            return split, read_pairs(dataset, split)
        except ValueError:
            continue
    raise ValueError(f"{dataset} has no image-caption pairs to evaluate on")


def evaluate_vlm(
    model_path: str,
    dataset_path: str,
    *,
    batch_size: int = 8,
    max_images: int = 500,
    max_new_tokens: int = 32,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    import torch

    say = report or (lambda p, m: None)
    split, pairs = _pick_split(Path(dataset_path))
    by_image: dict[Path, list[Pair]] = {}
    for pair in pairs:
        by_image.setdefault(pair.image, []).append(pair)
    images = list(by_image)[:max_images]
    chosen = [p for image in images for p in by_image[image]]

    say(5, "Loading the model")
    model, processor = vlm_runtime.load(model_path)
    prompt = vlm_runtime.trained_prompt(model_path)
    from PIL import Image

    predictions: list[str] = []
    for start in range(0, len(images), batch_size):
        opened = []
        for path in images[start : start + batch_size]:
            with Image.open(path) as img:
                opened.append(img.convert("RGB"))
        predictions.extend(vlm_runtime.caption_images(model, processor, opened, prompt, max_new_tokens, batch_size))
        say(10 + 60 * len(predictions) / len(images), f"Captioned {len(predictions)}/{len(images)} images")

    say(75, "Scoring the reference captions")
    batcher = PairBatcher(processor, model, prompt, max_length=64)
    device = next(model.parameters()).device
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(chosen), batch_size):
            part = chosen[start : start + batch_size]
            inputs = {k: v.to(device) for k, v in batcher.batch(part).items()}
            total += float(model(**inputs).loss) * len(part)
            count += len(part)
            say(75 + 20 * count / len(chosen), f"Scored {count}/{len(chosen)} pairs")
    loss = total / max(1, count)

    references = [[p.caption for p in by_image[image]] for image in images]
    exact = [tokens(h) in [tokens(r) for r in refs] for refs, h in zip(references, predictions, strict=True)]
    metrics = {
        "loss": round(loss, 4),
        "perplexity": round(math.exp(min(20, loss)), 2),
        "bleu4": round(bleu(references, predictions), 4),
        "cider": round(cider(references, predictions), 4),
        "exact_match": round(sum(exact) / max(1, len(exact)), 4),
        "images": len(images),
        "pairs": len(chosen),
        "mean_words": round(sum(len(tokens(h)) for h in predictions) / max(1, len(predictions)), 2),
    }
    rows = [
        {"image": img.name, "references": refs, "prediction": hyp, "exact": ok}
        for img, refs, hyp, ok in zip(images, references, predictions, exact, strict=True)
    ]
    rows.sort(key=lambda r: bool(r["exact"]))  # the wrong ones first
    return {
        "metrics": metrics,
        "samples": rows[:MAX_SAMPLES_SHOWN],
        "model_path": model_path,
        "dataset_path": dataset_path,
        "split": split,
        "prompt": prompt,
        "model_format": "vlm",
        "note": "a sample of the training split: no held-out split in this dataset" if split == "train" else None,
    }
