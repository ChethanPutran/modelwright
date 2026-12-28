"""The starter graph that writes a clip and its sound together, over the tokens of two tokenizers."""

from __future__ import annotations

from typing import Any

from backend.core.engines.model_studio.templates_multimodal import BYTES, TEXT, _sequence_model
from backend.core.engines.model_studio.templates_shared import CLIP_TOKENS
from backend.core.engines.model_studio.templates_shared import TOKENS as PICTURE_VOCAB
from modelwright_audio.templates_speech import SOUND_TOKENS
from modelwright_audio.templates_speech import TOKENS as SOUND_VOCAB

SOUNDING_CLIP = BYTES + PICTURE_VOCAB + SOUND_VOCAB + 3 + 1, (TEXT + 1) + (CLIP_TOKENS + 1) + (SOUND_TOKENS + 1)


def joint_av_writer() -> dict[str, Any]:
    vocab, length = SOUNDING_CLIP
    return _sequence_model(
        "joint_av_writer",
        f"Joint audio and video (small): one causal Transformer writes a description, the {CLIP_TOKENS} tokens of a clip "
        f"and the {SOUND_TOKENS} tokens of its sound in one sequence, so what is heard fits what is seen. Train a video "
        "tokenizer and a sound tokenizer first, then this with *Multimodal tokens, one by one* and "
        "parts=description+clip+sound.",
        vocab,
        length,
        causal=True,
        layers=4,
    )


def joint_templates() -> list[dict[str, Any]]:
    """Gallery entries (the fields of ``templates._templates``)."""
    return [
        {
            "id": "joint_av_writer",
            "name": "Joint audio and video",
            "modality": "multimodal",
            "rank": 7,
            "task": "Video with sound",
            "task_id": "multimodal_autoregressive",
            "description": "Writes a clip and its sound together.",
            "package": joint_av_writer(),
        },
    ]
