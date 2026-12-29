"""Speech from text: SpeechT5 (``microsoft/speecht5_tts`` with the HiFi-GAN vocoder, MIT) speaks each class's sentences
in the voices chosen, and each clip keeps its class as the label and its sentence as the transcript.

The output is an audio folder (``<label>/<index>.wav``, what the audio modality reads) or audio-transcript pairs
(``audio/`` plus ``manifest.jsonl``, D24 §3.1). Voices are the seven CMU ARCTIC speakers; each clip uses the x-vector of
a random utterance of its voice, so clips of one voice differ a little, as recordings do. Kokoro-82M was the first
choice, but its English phonemiser needs GPL-3 packages (D25 §8.17).

Runs through transformers (already installed), on the GPU when torch finds one; WAV files are written with the
standard library (16-bit, 16 kHz, mono).
"""

from __future__ import annotations

import io
import logging
import re
import wave
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.core.engines.data_generation.kinds.base import GeneratorKind, KindSettings
from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext, GeneratorError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "microsoft/speecht5_tts"
DEFAULT_VOCODER = "microsoft/speecht5_hifigan"
VOICES_REPO = "Matthijs/cmu-arctic-xvectors"  # 7,931 x-vectors of CMU ARCTIC utterances (MIT)
VOICES_FILE = "spkrec-xvect.zip"
VOICES = {
    "slt": "US female (slt)",
    "clb": "US female (clb)",
    "bdl": "US male (bdl)",
    "rms": "US male (rms)",
    "jmk": "Canadian male (jmk)",
    "awb": "Scottish male (awb)",
    "ksp": "Indian male (ksp)",
}
SPEAKER = re.compile(r"cmu_us_([a-z]+)_arctic")
SAMPLE_RATE = 16_000
HUB_REPO = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,96}$")
MAX_TEXT = 500  # characters; SpeechT5 reads at most 600 tokens of characters


class ClassText(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=MAX_TEXT)


class SpeechSettings(KindSettings):
    sentences: list[ClassText] = Field(
        default_factory=lambda: [
            ClassText(label="yes", text="Yes."),
            ClassText(label="yes", text="Yes, please."),
            ClassText(label="no", text="No."),
            ClassText(label="no", text="No, thank you."),
        ],
        min_length=1,
        max_length=1000,
        description="One row per sentence: the class it belongs to and what is said; classes take turns",
        json_schema_extra={
            "label": "Sentences",
            "type": "rows",
            "item_fields": [
                {"key": "label", "label": "Label", "type": "text"},
                {"key": "text", "label": "Text", "type": "text"},
            ],
        },
    )
    voices: list[str] = Field(
        default_factory=lambda: list(VOICES),
        min_length=1,
        description="Speakers the clips are spread over",
        json_schema_extra={
            "label": "Voices",
            "type": "multiselect",
            "options": [{"value": key, "label": label} for key, label in VOICES.items()],
        },
    )
    model: str = Field(
        default=DEFAULT_MODEL,
        description="A SpeechT5 text-to-speech model on the Hugging Face Hub (org/name)",
        json_schema_extra={"label": "Model", "type": "text", "advanced": True},
    )
    vocoder: str = Field(
        default=DEFAULT_VOCODER,
        description="The vocoder that turns its spectrograms into sound",
        json_schema_extra={"label": "Vocoder", "type": "text", "advanced": True},
    )
    text_column: str = Field(
        default="transcript",
        min_length=1,
        description="Audio-transcript pairs read 'transcript'",
        json_schema_extra={"label": "Transcript column", "type": "text", "advanced": True},
    )
    label_column: str = Field(
        default="label", min_length=1, json_schema_extra={"label": "Label column", "type": "text", "advanced": True}
    )

    @field_validator("model", "vocoder")
    @classmethod
    def _hub_repo(cls, value: str) -> str:
        value = value.strip()
        if not HUB_REPO.match(value):
            raise ValueError("enter a Hugging Face Hub model as org/name")
        return value

    @field_validator("voices")
    @classmethod
    def _known_voices(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - set(VOICES))
        if unknown:
            raise ValueError(f"unknown voice(s) {', '.join(unknown)}; choose from {', '.join(VOICES)}")
        return list(dict.fromkeys(value))


@dataclass
class SpeechModel:
    """What generation needs of a text-to-speech model; tests pass their own through ``GenerationContext``."""

    speak: Callable[[str, np.ndarray], np.ndarray]  # text, 512-d x-vector -> waveform at SAMPLE_RATE
    voices: dict[str, np.ndarray]  # speaker -> its utterances' x-vectors [n, 512]
    device: str


def load_voices() -> dict[str, np.ndarray]:
    """The CMU ARCTIC x-vectors by speaker, downloaded once into the Hub cache (a 17 MB zip of .npy files)."""
    from huggingface_hub import hf_hub_download

    archive = hf_hub_download(VOICES_REPO, VOICES_FILE, repo_type="dataset")
    found: dict[str, list[np.ndarray]] = {}
    with zipfile.ZipFile(archive) as zf:
        for name in sorted(zf.namelist()):
            match = SPEAKER.search(name)
            if match and name.endswith(".npy"):
                found.setdefault(match.group(1), []).append(np.load(io.BytesIO(zf.read(name)), allow_pickle=False))
    return {speaker: np.stack(vectors).astype(np.float32) for speaker, vectors in found.items()}


def load_speech_model(model: str, vocoder: str, voices: dict[str, np.ndarray] | None = None) -> SpeechModel:
    """SpeechT5 and its vocoder (Hub repositories or local folders) on the GPU when there is one. Blocking."""
    import torch
    from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Loading the speech model %s with %s on %s", model, vocoder, device)
    processor: Any = SpeechT5Processor.from_pretrained(model)
    tts: Any = SpeechT5ForTextToSpeech.from_pretrained(model).to(device).eval()
    sound: Any = SpeechT5HifiGan.from_pretrained(vocoder).to(device).eval()

    def speak(text: str, xvector: np.ndarray) -> np.ndarray:
        ids = processor(text=text, return_tensors="pt")["input_ids"].to(device)
        embedding = torch.tensor(xvector, dtype=torch.float32, device=device)[None, :]
        with torch.no_grad():
            waveform = tts.generate_speech(ids, embedding, vocoder=sound)
        return np.asarray(waveform.float().cpu().numpy(), dtype=np.float32)

    return SpeechModel(speak, voices if voices is not None else load_voices(), device)


def write_wav(path: Any, waveform: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """16-bit mono PCM; values are clipped to [-1, 1]."""
    pcm = (np.clip(waveform, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(pcm.tobytes())


def generate_speech(s: SpeechSettings, rows: int, ctx: GenerationContext) -> Iterator[GeneratedRecord]:
    folder = ctx.folder()
    ctx.progress(0.0, f"Loading {s.model}")
    try:
        model: SpeechModel = (
            ctx.model_loader(s) if ctx.model_loader is not None else load_speech_model(s.model, s.vocoder)
        )
    except (OSError, ValueError) as exc:
        raise GeneratorError(f"Cannot load the speech model {s.model}: {exc}", "settings.model") from exc
    missing = [v for v in s.voices if v not in model.voices]
    if missing:
        raise GeneratorError(f"No speaker embeddings for {', '.join(missing)}", "settings.voices")
    ctx.metrics["device"] = model.device
    rng = np.random.default_rng(ctx.seed)
    labels = list(dict.fromkeys(c.label for c in s.sentences))
    by_label = {label: [c for c in s.sentences if c.label == label] for label in labels}
    seconds = 0.0
    for index in range(rows):
        ctx.checkpoint()
        label = labels[index % len(labels)]  # classes take turns, so they come out balanced
        sentence = by_label[label][(index // len(labels)) % len(by_label[label])]
        voice = s.voices[(index // len(labels)) % len(s.voices)]
        vectors = model.voices[voice]
        waveform = model.speak(sentence.text, vectors[int(rng.integers(len(vectors)))])
        target = folder / label / f"{index:07d}.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        write_wav(target, waveform)
        seconds += len(waveform) / SAMPLE_RATE
        fields = {s.label_column: label, s.text_column: sentence.text, "voice": voice}
        yield GeneratedRecord(fields, audio=target)
        ctx.progress((index + 1) / rows, f"Spoke {index + 1:,} of {rows:,} clips")
    ctx.metrics["audio_seconds"] = round(seconds, 1)


KINDS = [
    GeneratorKind(
        id="audio.speech",
        name="Speech from text (SpeechT5)",
        modality="audio",
        description="SpeechT5 speaks your sentences in up to seven voices; each clip keeps its class and transcript.",
        settings=SpeechSettings,
        output="audio_folder",
        label_field="label_column",
        generate=generate_speech,
        calls_model=True,
    ),
]
