"""A language model as judge (RLAIF, arXiv 2309.00267): it rates one answer, or picks the better of two.

The verdict is read from the probabilities of the judge's next token ("Yes" against "No", "A" against "B"), so one pass
gives a graded score and nothing has to be parsed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from backend.core.engines.ml.evaluation.judges import JudgeSpec
from modelwright_llm.data import encode_prompt
from modelwright_llm.models import device_of, forward, load_model, load_tokenizer

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

MAX_PROMPT_TOKENS = 1024
RATE = "Question:\n{prompt}\n\nAnswer:\n{answer}\n\nIs this answer {criteria}? Reply with only Yes or No."
COMPARE = (
    "Question:\n{prompt}\n\nAnswer A:\n{a}\n\nAnswer B:\n{b}\n\n"
    "Which answer is more {criteria}? Reply with only A or B."
)


def _choice_tokens(tok: PreTrainedTokenizerBase, words: tuple[str, str]) -> tuple[list[int], list[int]]:
    """The first token of each word, with and without a space before it."""
    found = []
    for word in words:
        ids = {cast(list[int], tok(text, add_special_tokens=False)["input_ids"])[0] for text in (word, f" {word}")}
        found.append(ids)
    first, second = found[0] - found[1], found[1] - found[0]
    if not first or not second:
        raise ValueError(f"This judge's tokenizer cannot tell {words[0]!r} from {words[1]!r}; use another judge model")
    return sorted(first), sorted(second)


class Judge:
    def __init__(self, source: str, criteria: str, batch_size: int = 8, device: str = "auto") -> None:
        self.device = device_of(device)
        self.tok = load_tokenizer(source)
        self.model = load_model(source, self.device)
        self.criteria, self.batch_size = criteria, batch_size

    def _probability(self, questions: Sequence[str], words: tuple[str, str]) -> list[float]:
        """How likely the judge's reply starts with the first word rather than the second."""
        import torch

        yes, no = _choice_tokens(self.tok, words)
        out: list[float] = []
        for start in range(0, len(questions), self.batch_size):
            rows = [encode_prompt(self.tok, q)[-MAX_PROMPT_TOKENS:] for q in questions[start : start + self.batch_size]]
            width = max(map(len, rows))
            pad = cast(int, self.tok.pad_token_id)
            ids = torch.tensor([[pad] * (width - len(r)) + r for r in rows], device=self.device)
            attention = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], device=self.device)
            with torch.no_grad():
                last = forward(self.model, ids, attention).logits[:, -1].float()
            pair = torch.stack([last[:, yes].logsumexp(-1), last[:, no].logsumexp(-1)], -1)
            out.extend(pair.softmax(-1)[:, 0].tolist())
        return out

    def rate(self, prompts: Sequence[str], answers: Sequence[str]) -> list[float]:
        """A score from 0 to 1 for each answer."""
        asked = [RATE.format(prompt=p, answer=a, criteria=self.criteria) for p, a in zip(prompts, answers, strict=True)]
        return self._probability(asked, ("Yes", "No"))

    def compare(self, prompts: Sequence[str], first: Sequence[str], second: Sequence[str]) -> list[float]:
        """How likely the first answer is the better one. Both orders are asked, as judges favour a position."""
        rows = list(zip(prompts, first, second, strict=True))
        shown = [COMPARE.format(prompt=p, a=a, b=b, criteria=self.criteria) for p, a, b in rows]
        swapped = [COMPARE.format(prompt=p, a=b, b=a, criteria=self.criteria) for p, a, b in rows]
        return [
            (x + 1 - y) / 2
            for x, y in zip(self._probability(shown, ("A", "B")), self._probability(swapped, ("A", "B")), strict=True)
        ]


JUDGE = JudgeSpec(id="language_model", label="A language model as judge", create=Judge)

__all__ = ["JUDGE", "Judge"]
