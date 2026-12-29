"""Generated data for the samples: answers people would prefer, and sums with their answers. Deterministic, from small
grammars; the texts are made up."""

from __future__ import annotations

import json
import random
from typing import Any

ANSWER_PAIRS = 1200
SUMS = 1500

_TOPICS = {
    "a fox": ("berries and mice", "in a den", "at night"),
    "an owl": ("mice and beetles", "in a hollow tree", "at night"),
    "a rabbit": ("grass and clover", "in a burrow", "at dawn"),
    "a turtle": ("plants and snails", "near a pond", "in the morning"),
    "a crow": ("seeds and insects", "in a tall tree", "all day"),
    "a hedgehog": ("worms and beetles", "under leaves", "at night"),
    "a squirrel": ("nuts and seeds", "in an oak tree", "in the morning"),
    "a beaver": ("bark and leaves", "in a lodge", "in the evening"),
}
_ASKED = (("What does {it} eat?", "eats"), ("Where does {it} live?", "lives"), ("When is {it} awake?", "is awake"))
_OPENINGS = ("Good question!", "Happy to help.", "Of course.", "Sure.")
_CLOSINGS = ("Would you like to know more?", "Ask me anything else.", "I hope that helps.")
_RUDE = ("Look it up yourself.", "Why do you ask me?", "No idea, go away.", "That is a boring question.")


def _jsonl(name: str, rows: list[dict[str, Any]]) -> tuple[str, bytes]:
    return name, ("\n".join(json.dumps(row) for row in rows) + "\n").encode()


def answer_pairs_jsonl(seed: int = 17) -> tuple[str, bytes]:
    """Questions about animals with a friendly, right answer (``chosen``) and a rude one (``rejected``). ``text`` is
    the question with either answer, so a model trained on it does both until the preferences teach it not to."""
    rng = random.Random(seed)
    rows = []
    for i in range(ANSWER_PAIRS):
        animal = rng.choice(list(_TOPICS))
        which = rng.randrange(len(_ASKED))
        question, verb = _ASKED[which]
        prompt = question.format(it=animal)
        fact = f"{animal.capitalize()} {verb} {_TOPICS[animal][which]}."
        chosen = f"{rng.choice(_OPENINGS)} {fact} {rng.choice(_CLOSINGS)}"
        rejected = rng.choice(_RUDE)
        shown = chosen if i % 2 else rejected
        rows.append({"text": f"{prompt}\n{shown}", "prompt": prompt, "chosen": chosen, "rejected": rejected})
    return _jsonl("answer_pairs.jsonl", rows)


def sums_jsonl(seed: int = 19) -> tuple[str, bytes]:
    """Small sums with their ``answer``. One worked example in three (``text``) is wrong, so there is something left
    for reinforcement to correct."""
    rng = random.Random(seed)
    rows = []
    for i in range(SUMS):
        a, b = rng.randint(0, 5), rng.randint(0, 5)
        prompt, right = f"What is {a} plus {b}?", a + b
        shown = right if i % 3 else rng.randint(0, 10)
        rows.append({"text": f"{prompt}\nThe answer is {shown}.", "prompt": prompt, "answer": str(right)})
    return _jsonl("sums.jsonl", rows)
