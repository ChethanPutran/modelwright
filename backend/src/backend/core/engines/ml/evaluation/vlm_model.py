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
from backend.core.engines.ml.evaluation.rouge import rouge
from backend.core.engines.ml.modalities.image_text.data import Pair
from backend.core.engines.ml.modalities.image_text.vlm import PairBatcher
from backend.core.engines.ml.modalities.multimodal.pairs import PROMPT_KEY, vlm_pairs
from backend.core.engines.ml.runtime import vlm_runtime

SPLITS = ("test", "validation", "train")
MAX_SAMPLES_SHOWN = 25


def _pick_split(dataset: Path) -> tuple[str, list[Pair]]:
    for split in SPLITS:
        try:
            return split, vlm_pairs(dataset, split)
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
    say(5, "Loading the model")
    model, processor = vlm_runtime.load(model_path)
    prompt = vlm_runtime.trained_prompt(model_path)
    # One item per (image, prompt): an image-text pair has the run's prompt, a multimodal example its own, so the same
    # image asked two questions is two items, each scored against its own references.
    by_item: dict[tuple[Path, str], list[Pair]] = {}
    for pair in pairs:
        by_item.setdefault((pair.image, str(pair.extra.get(PROMPT_KEY) or prompt)), []).append(pair)
    row_prompts = any(PROMPT_KEY in p.extra for p in pairs)
    items = list(by_item)[:max_images]
    images = [image for image, _ in items]
    chosen = [p for item in items for p in by_item[item]]
    from PIL import Image

    predictions: list[str] = []
    for start in range(0, len(items), batch_size):
        # a batch shares one prompt: consecutive items with the same prompt are captioned together
        window = items[start : start + batch_size]
        batch_predictions: dict[int, str] = {}
        for asked in dict.fromkeys(question for _, question in window):
            positions = [i for i, (_, question) in enumerate(window) if question == asked]
            opened = []
            for i in positions:
                with Image.open(window[i][0]) as img:
                    opened.append(img.convert("RGB"))
            for i, text in zip(positions, vlm_runtime.caption_images(model, processor, opened, asked, max_new_tokens, batch_size), strict=True):
                batch_predictions[i] = text
        predictions.extend(batch_predictions[i] for i in range(len(window)))
        say(10 + 60 * len(predictions) / len(items), f"Answered {len(predictions)}/{len(items)} images")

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

    references = [[p.caption for p in by_item[item]] for item in items]
    exact = [tokens(h) in [tokens(r) for r in refs] for refs, h in zip(references, predictions, strict=True)]
    metrics = {
        "loss": round(loss, 4),
        "perplexity": round(math.exp(min(20, loss)), 2),
        "bleu4": round(bleu(references, predictions), 4),
        "cider": round(cider(references, predictions), 4),
        "rouge_l": round(rouge(references, predictions)["rouge_l"], 4),
        "exact_match": round(sum(exact) / max(1, len(exact)), 4),
        "images": len(images),
        "pairs": len(chosen),
        "mean_words": round(sum(len(tokens(h)) for h in predictions) / max(1, len(predictions)), 2),
    }
    rows = [
        {
            "image": img.name,
            **({"prompt": question} if row_prompts else {}),  # only a multimodal dataset asks different questions
            "references": refs,
            "prediction": hyp,
            "exact": ok,
        }
        for (img, question), refs, hyp, ok in zip(items, references, predictions, exact, strict=True)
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
