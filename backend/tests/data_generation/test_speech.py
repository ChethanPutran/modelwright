"""Speech from text (``audio.speech``, D25 phase 4b): classes take turns, voices are spread, each clip is a 16 kHz mono
WAV under its label with its transcript, the seed fixes the clips, and a real (tiny, random) SpeechT5 speaks offline."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from backend.core.engines.data_generation import GENERATOR_KINDS, GenerationContext, default_document, generate, parse
from backend.core.engines.data_generation.kinds.speech import (
    SAMPLE_RATE,
    SpeechModel,
    SpeechSettings,
    load_speech_model,
)


def fake_model() -> SpeechModel:
    """A tone per text whose pitch comes from the x-vector, so voices and seeds change the clip."""

    def speak(text: str, xvector: np.ndarray) -> np.ndarray:
        t = np.arange(int(SAMPLE_RATE * 0.05 * len(text))) / SAMPLE_RATE
        return (0.3 * np.sin(2 * np.pi * (200 + 50 * float(xvector[0])) * t)).astype(np.float32)

    rng = np.random.default_rng(0)
    voices = {voice: rng.normal(size=(4, 512)).astype(np.float32) for voice in ("slt", "bdl", "ksp")}
    return SpeechModel(speak, voices, "cpu")


def _document(**settings: Any) -> dict[str, Any]:
    document = default_document(GENERATOR_KINDS["audio.speech"])
    document["settings"] |= settings
    return document


def test_classes_take_turns_voices_spread_and_clips_are_wavs_with_transcripts(tmp_path: Path) -> None:
    model = fake_model()
    ctx = GenerationContext(seed=4, work_dir=tmp_path, model_loader=lambda s: model)
    document = _document(voices=["slt", "bdl"])
    assert document["output"]["format"] == "audio_folder"
    assert [v["id"] for v in document["verifiers"]] == ["validity", "dedup", "balance"]
    document["verifiers"] = []  # the kind alone: dedup would rightly drop a clip that repeats text and x-vector
    result = generate(parse(document), 8, ctx)
    fields = [r.fields for r in result.records]
    assert [f["label"] for f in fields] == ["yes", "no"] * 4
    assert {f["transcript"] for f in fields if f["label"] == "yes"} == {"Yes.", "Yes, please."}
    assert {f["voice"] for f in fields} == {"slt", "bdl"}
    for record in result.records:
        assert record.audio is not None and record.audio.parent.name == record.fields["label"]
        with wave.open(str(record.audio)) as clip:
            assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (SAMPLE_RATE, 1, 2)
            assert clip.getnframes() > 0
    assert ctx.metrics["device"] == "cpu" and ctx.metrics["audio_seconds"] > 0

    again = generate(
        parse(document), 8, GenerationContext(seed=4, work_dir=tmp_path / "b", model_loader=lambda s: model)
    )
    assert [r.audio.read_bytes() for r in again.records] == [r.audio.read_bytes() for r in result.records]  # type: ignore[union-attr]


def test_the_settings_refuse_unknown_voices_and_paths_and_missing_embeddings(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="unknown voice"):
        SpeechSettings(voices=["slt", "nobody"])
    with pytest.raises(ValidationError, match="org/name"):
        SpeechSettings(model="/srv/models/tts")
    ctx = GenerationContext(seed=0, work_dir=tmp_path, model_loader=lambda s: fake_model())
    with pytest.raises(Exception, match="No speaker embeddings for clb"):
        generate(parse(_document(voices=["clb"])), 2, ctx)
    image = default_document(GENERATOR_KINDS["image.shapes"])
    with pytest.raises(Exception, match="needs audio clips"):
        parse({**image, "output": {**image["output"], "format": "audio_folder"}})


def _tiny_speecht5(folder: Path) -> tuple[Path, Path]:
    """SpeechT5 and a HiFi-GAN vocoder with tiny random weights and a character tokenizer, saved as model folders."""
    import sentencepiece as spm
    import torch
    from transformers import (
        SpeechT5Config,
        SpeechT5FeatureExtractor,
        SpeechT5ForTextToSpeech,
        SpeechT5HifiGan,
        SpeechT5HifiGanConfig,
        SpeechT5Processor,
        SpeechT5Tokenizer,
    )

    corpus = folder / "corpus.txt"
    corpus.write_text("yes please\nno thank you\n")
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(folder / "spm_char"),
        model_type="char",
        vocab_size=16,
        character_coverage=1.0,
        bos_id=0,
        pad_id=1,
        eos_id=2,
        unk_id=3,
        minloglevel=2,
    )
    tokenizer = SpeechT5Tokenizer(str(folder / "spm_char.model"))
    torch.manual_seed(0)
    config = SpeechT5Config(
        vocab_size=len(tokenizer) + 4,
        hidden_size=16,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        speech_decoder_prenet_units=16,
        speech_decoder_postnet_units=16,
        speech_decoder_postnet_layers=2,
        max_text_positions=64,
        max_speech_positions=256,
    )
    tts, vocoder = folder / "tts", folder / "vocoder"
    SpeechT5ForTextToSpeech(config).save_pretrained(tts)
    SpeechT5Processor(feature_extractor=SpeechT5FeatureExtractor(), tokenizer=tokenizer).save_pretrained(tts)
    SpeechT5HifiGan(
        SpeechT5HifiGanConfig(
            upsample_initial_channel=16,
            upsample_rates=[4, 4],
            upsample_kernel_sizes=[8, 8],
            resblock_kernel_sizes=[3],
            resblock_dilation_sizes=[[1, 3]],
        )
    ).save_pretrained(vocoder)
    return tts, vocoder


def test_a_real_speecht5_loads_from_folders_and_speaks(tmp_path: Path) -> None:
    tts, vocoder = _tiny_speecht5(tmp_path)
    voices = {"slt": np.random.default_rng(0).normal(size=(2, 512)).astype(np.float32)}
    model = load_speech_model(str(tts), str(vocoder), voices)
    ctx = GenerationContext(seed=0, work_dir=tmp_path / "out", model_loader=lambda s: model)
    result = generate(parse(_document(voices=["slt"])), 2, ctx)
    assert [r.fields["label"] for r in result.records] == ["yes", "no"]
    with wave.open(str(result.records[0].audio)) as clip:
        assert clip.getframerate() == SAMPLE_RATE and clip.getnframes() > 0
