"""Tokenize: each text as the token ids of a tokenizer (a Hugging Face Hub name, a tokenizer folder or a
tokenizer.json), truncated and optionally padded to a fixed length."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings, opt

PAD_TOKENS = ("[PAD]", "<pad>", "<|pad|>")  # what a tokenizer.json without its settings may call its padding token
_tokenizers: dict[str, Any] = {}
_lock = threading.Lock()


class TokenizeSettings(StepSettings):
    column: str = Field(default="text", json_schema_extra={"label": "Text column", "type": "text", "columns": "one"})
    tokenizer: str = Field(
        default="",
        description="A Hugging Face Hub name (gpt2), or the absolute path of a tokenizer folder or tokenizer.json under"
        " the runtime folder or INPUT_PATH_ROOTS",
        json_schema_extra={"label": "Tokenizer", "type": "text"},
    )
    max_length: int = Field(default=512, ge=1, le=131_072, json_schema_extra={"label": "Most tokens", "type": "number"})
    padding: Literal["none", "max_length"] = Field(
        default="none",
        json_schema_extra={
            "label": "Pad",
            "type": "select",
            "options": [opt("none", "No"), opt("max_length", "To the most tokens")],
        },
    )


def load_tokenizer(name: str, ctx: RunContext) -> Any:
    """The tokenizer, loaded once per process: a tokenizer.json or an absolute folder path (checked like any input
    path), else a Hub name."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    local = name.endswith(".json") or Path(name).is_absolute()
    path = ctx.check_path(name) if local else None
    key = str(path or name)
    with _lock:
        if key not in _tokenizers:
            if path is not None and path.is_file():
                _tokenizers[key] = PreTrainedTokenizerFast(tokenizer_file=str(path))  # type: ignore[no-untyped-call]
            else:
                _tokenizers[key] = AutoTokenizer.from_pretrained(key)
        return _tokenizers[key]


def run_tokenize(node_id: str, s: TokenizeSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    if not s.column.strip():
        raise StepError("Enter the text column", node_id, "column")
    if not s.tokenizer.strip():
        raise StepError("Enter a tokenizer", node_id, "tokenizer")
    if rows and not any(s.column in row.fields for row in rows):
        raise StepError(f"No column {s.column!r} in the input", node_id, "column")
    try:
        tokenizer = load_tokenizer(s.tokenizer.strip(), ctx)
    except (OSError, ValueError) as exc:
        raise StepError(f"Cannot load the tokenizer {s.tokenizer!r}: {exc}", node_id, "tokenizer") from exc
    if s.padding == "max_length" and tokenizer.pad_token is None:
        vocab = tokenizer.get_vocab()
        pad = next((token for token in PAD_TOKENS if token in vocab), tokenizer.eos_token)  # GPT-2 pads with its EOS
        if pad is None:
            raise StepError("This tokenizer has no padding token; choose Pad: No", node_id, "padding")
        tokenizer.pad_token = pad
    out = []
    for row in rows:
        ctx.checkpoint()
        if s.column not in row.fields:
            out.append(row)
            continue
        encoded = tokenizer(
            str(row.fields.get(s.column) or ""),
            truncation=True,
            max_length=s.max_length,
            padding="max_length" if s.padding == "max_length" else False,
        )
        ids = list(encoded["input_ids"])
        mask = list(encoded["attention_mask"])
        out.append(row.with_fields(input_ids=ids, attention_mask=mask, n_tokens=sum(mask)))
    return StepResult(out)


STEP = StepDef(
    id="tokenize",
    name="Tokenize",
    category="transform",
    description="Adds the token ids, attention mask and token count of each text, truncated and optionally padded.",
    settings=TokenizeSettings,
    run=run_tokenize,
    summary=lambda s: f"{s.tokenizer or '?'} · ≤ {s.max_length} tokens" + (" · padded" if s.padding != "none" else ""),
    modalities=("text",),
)
