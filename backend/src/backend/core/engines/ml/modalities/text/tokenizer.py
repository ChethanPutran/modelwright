"""
Train a tokenizer on a corpus with Hugging Face `tokenizers` and save it as
a fast tokenizer directory that `AutoTokenizer.from_pretrained` loads.

    bpe            byte-level BPE (GPT-2 style; never produces unknown tokens)
    wordpiece      BERT-style WordPiece with [CLS]/[SEP]/[MASK]
    unigram        SentencePiece-style Unigram (also: "sentencepiece")
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .corpus import load_texts

ALIASES = {"sentencepiece": "unigram", "byte_bpe": "bpe", "bytelevel": "bpe"}
SUPPORTED = ("bpe", "wordpiece", "unigram")


def train_tokenizer(
    dataset_path: str,
    output_dir: Path,
    tokenizer_type: str = "bpe",
    vocab_size: int = 8000,
    min_frequency: int = 2,
    text_field: str | None = None,
    lowercase: bool = False,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    report = report or (lambda p, m: None)
    kind = ALIASES.get(tokenizer_type.lower(), tokenizer_type.lower())
    if kind not in SUPPORTED:
        raise ValueError(f"Unknown tokenizer type {tokenizer_type!r}; use one of {(*SUPPORTED, 'sentencepiece')}")

    report(5, f"Reading corpus {dataset_path}")
    texts = load_texts(dataset_path, split="train", field=text_field)
    if not texts:
        raise ValueError(f"No text found in {dataset_path}")
    total_chars = sum(len(t) for t in texts)
    report(15, f"Training {kind} tokenizer (vocab {vocab_size}) on {len(texts)} texts, {total_chars:,} characters")

    trainer: trainers.Trainer
    if kind == "bpe":
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        special = ["<|endoftext|>", "<pad>"]
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tokens = {
            "bos_token": "<|endoftext|>",
            "eos_token": "<|endoftext|>",
            "unk_token": "<|endoftext|>",
            "pad_token": "<pad>",
        }
    elif kind == "wordpiece":
        tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
        tok.normalizer = normalizers.BertNormalizer(lowercase=lowercase)
        tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        tok.decoder = decoders.WordPiece()
        special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        trainer = trainers.WordPieceTrainer(
            vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=special, show_progress=False
        )
        tokens = {
            "unk_token": "[UNK]",
            "pad_token": "[PAD]",
            "cls_token": "[CLS]",
            "sep_token": "[SEP]",
            "mask_token": "[MASK]",
        }
    else:  # unigram
        tok = Tokenizer(models.Unigram())
        tok.normalizer = normalizers.Sequence([normalizers.NFKC()] + ([normalizers.Lowercase()] if lowercase else []))
        tok.pre_tokenizer = pre_tokenizers.Metaspace()
        tok.decoder = decoders.Metaspace()
        special = ["<pad>", "<unk>", "<s>", "</s>"]
        trainer = trainers.UnigramTrainer(
            vocab_size=vocab_size, special_tokens=special, unk_token="<unk>", show_progress=False
        )
        tokens = {"unk_token": "<unk>", "pad_token": "<pad>", "bos_token": "<s>", "eos_token": "</s>"}

    tok.train_from_iterator(texts, trainer=trainer, length=len(texts))
    if kind == "wordpiece":
        cls_id, sep_id = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
        tok.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]",
            pair="[CLS] $A [SEP] $B:1 [SEP]:1",
            special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)],
        )

    report(80, "Saving tokenizer")
    make_fast: Callable[..., PreTrainedTokenizerFast] = PreTrainedTokenizerFast  # untyped in transformers
    fast = make_fast(tokenizer_object=tok, **tokens)
    output_dir.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(str(output_dir))

    sample = texts[: min(200, len(texts))]
    n_tokens = sum(len(fast(t, add_special_tokens=False)["input_ids"]) for t in sample)
    n_chars = sum(len(t) for t in sample)
    example = texts[0][:200]
    stats: dict[str, Any] = {
        "tokenizer_type": kind,
        "requested_vocab_size": vocab_size,
        "vocab_size": fast.vocab_size + len(fast.get_added_vocab()),
        "texts": len(texts),
        "characters": total_chars,
        "chars_per_token": round(n_chars / max(1, n_tokens), 2),
        "avg_tokens_per_text": round(n_tokens / max(1, len(sample)), 1),
        "special_tokens": tokens,
        "example": {"text": example, "tokens": fast.tokenize(example)[:40]},
    }
    if stats["vocab_size"] < vocab_size:
        stats["note"] = (
            f"Corpus only supports {stats['vocab_size']} tokens "
            f"(asked for {vocab_size}); collect more text for a larger vocabulary."
        )
    (output_dir / "tokenizer_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return {"output_path": str(output_dir), "tokenizer_path": str(output_dir), "stats": stats}
