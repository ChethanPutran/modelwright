"""Reads what each method learns from: pairs of answers, single answers marked good or bad, or prompts.

Columns are found by their usual names, so the common Hugging Face datasets work as they are. An answer or a prompt may
be a text or a list of chat messages.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from backend.core.engines.ml.runtime.records import CorpusError, load_records, resolve_split

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedTokenizerBase

PROMPT_COLUMNS = ("prompt", "question", "instruction", "query", "input")
ANSWER_COLUMNS = ("answer", "solution", "target", "completion", "response", "output")
COMPLETION_COLUMNS = ("completion", "response", "output", "answer")
LABEL_COLUMNS = ("label", "good", "preferred")
NO = {"", "0", "false", "no", "bad", "rejected", "none", "0.0"}
MIN_FOR_VALIDATION = 5  # fewer examples than this: none are held out


@dataclass(frozen=True)
class Pair:
    prompt: str
    chosen: str
    rejected: str


@dataclass(frozen=True)
class Judged:
    prompt: str
    completion: str
    good: bool


@dataclass(frozen=True)
class Prompt:
    prompt: str
    answer: str = ""


def _text(value: Any) -> str:
    """A text as it is; of a list of chat messages, the last one's content."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Sequence) or hasattr(value, "tolist"):
        messages = list(value)
        last = messages[-1] if messages else ""
        return str(last.get("content") or "").strip() if isinstance(last, dict) else str(last).strip()
    return str(value).strip()


def _first(record: dict[str, Any], names: Sequence[str]) -> Any:
    return next((record[n] for n in names if record.get(n) is not None), None)


def _prompt(record: dict[str, Any]) -> str:
    found = _text(_first(record, PROMPT_COLUMNS))
    chosen = record.get("chosen")
    if not found and chosen is not None and not isinstance(chosen, str) and len(chosen) > 1:
        return _text(list(chosen)[:-1])  # the question is the message before the answer
    return found


def pairs(records: list[dict[str, Any]]) -> list[Pair]:
    """Rows with a better and a worse answer; a row where they are the same or one is empty teaches nothing."""
    out = [Pair(_prompt(r), _text(r.get("chosen")), _text(r.get("rejected"))) for r in records]
    kept = [p for p in out if p.chosen and p.rejected and p.chosen != p.rejected]
    if not kept:
        raise CorpusError("This method needs rows with 'prompt', 'chosen' and 'rejected' (two different answers)")
    return kept


def judged(records: list[dict[str, Any]]) -> list[Judged]:
    """Rows with one answer and whether it is good; a pair counts as one good and one bad answer."""
    if any(r.get("chosen") is not None for r in records):
        return [
            j for p in pairs(records) for j in (Judged(p.prompt, p.chosen, True), Judged(p.prompt, p.rejected, False))
        ]
    out = []
    for r in records:
        label, completion = _first(r, LABEL_COLUMNS), _text(_first(r, COMPLETION_COLUMNS))
        if label is not None and completion:
            out.append(Judged(_prompt(r), completion, str(label).strip().lower() not in NO))
    if len({j.good for j in out}) < 2:  # noqa: PLR2004
        raise CorpusError(
            "KTO needs good and bad answers: 'prompt', 'completion' and 'label', or chosen/rejected pairs"
        )
    return out


def prompts(records: list[dict[str, Any]], need_answer: bool) -> list[Prompt]:
    """The questions to sample answers for, with the right answer when the reward compares with it."""
    out = [Prompt(_prompt(r), _text(_first(r, ANSWER_COLUMNS))) for r in records]
    kept = [p for p in out if p.prompt and (p.answer or not need_answer)]
    if not kept:
        wanted = "'prompt' and 'answer'" if need_answer else "'prompt'"
        raise CorpusError(f"This method needs rows with {wanted} (or question, instruction)")
    return kept


def load_split(path: str, validation_split: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(training rows, validation rows): the dataset's validation file, or the first rows of the training ones."""
    train = load_records(path, "train")
    if not str(path).startswith(("s3://", "hf://")) and resolve_split(Path(path), "validation"):
        return train, load_records(path, "validation")
    if validation_split <= 0 or len(train) < MIN_FOR_VALIDATION:
        return train, []
    held = max(1, int(len(train) * validation_split))
    return train[held:], train[:held]


# -- tokens -------------------------------------------------------------------------------------------------------


def render_prompt(tok: PreTrainedTokenizerBase, prompt: str) -> str:
    """The prompt as the model reads it: through the tokenizer's chat template, or on a line of its own."""
    if getattr(tok, "chat_template", None):
        message = [{"role": "user", "content": prompt}]
        return cast(str, tok.apply_chat_template(message, tokenize=False, add_generation_prompt=True))
    return f"{prompt}\n" if prompt else ""


def encode_prompt(tok: PreTrainedTokenizerBase, prompt: str) -> list[int]:
    ids = cast(list[int], tok(render_prompt(tok, prompt), add_special_tokens=False)["input_ids"])
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    return ids or [cast(int, start if start is not None else tok.pad_token_id)]


@dataclass(frozen=True)
class Encoded:
    ids: list[int]
    prompt_tokens: int


def encode(tok: PreTrainedTokenizerBase, prompt: str, completion: str, max_length: int) -> Encoded:
    """Prompt and answer in at most ``max_length`` tokens: the prompt loses its beginning first, then the answer its
    end."""
    answer = cast(list[int], tok(completion, add_special_tokens=False)["input_ids"])
    if tok.eos_token_id is not None:
        answer = [*answer, cast(int, tok.eos_token_id)]
    answer = answer[: max_length - 1]
    question = encode_prompt(tok, prompt)[-(max_length - len(answer)) :]
    return Encoded(question + answer, len(question))


@dataclass(frozen=True)
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    answer_mask: torch.Tensor  # on the tokens ``losses.token_logprobs`` returns: [B, T-1]


def collate(rows: Sequence[Encoded], pad_id: int, device: torch.device) -> Batch:
    import torch

    width = max(len(r.ids) for r in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    attention = torch.zeros_like(ids)
    answer = torch.zeros(len(rows), width)
    for i, row in enumerate(rows):
        ids[i, : len(row.ids)] = torch.tensor(row.ids)
        attention[i, : len(row.ids)] = 1
        answer[i, row.prompt_tokens : len(row.ids)] = 1
    return Batch(ids.to(device), attention.to(device), answer[:, 1:].to(device))
