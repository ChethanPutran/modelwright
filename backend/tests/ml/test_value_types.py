"""The value types components exchange (D29 §4): what may feed what, and how examples become a batch."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from backend.core.engines.ml.runtime.values import (
    ValueType,
    ValueTypeError,
    batch,
    check_connections,
    mismatch,
    register_kind,
    unregister_kind,
)

WORDS = ValueType("ids", ("sequence",), (None,), refers="vocabulary", vocabulary="tok-a")
LABEL = ValueType("ids", refers="classes", classes=("cat", "dog"))
PICTURE = ValueType("array", ("channel", "height", "width"), (3, 8, 8), normalization="imagenet")


def test_what_fits() -> None:
    assert mismatch(WORDS, WORDS) is None
    assert mismatch(WORDS, ValueType("ids")) is None  # a taker that says nothing takes any ids
    assert mismatch(PICTURE, ValueType("array", ("channel", "height", "width"), (3, None, None))) is None


@pytest.mark.parametrize(
    ("given", "taken", "why"),
    [
        (LABEL, WORDS, "axes"),
        (ValueType("ids", ("sequence",), (None,), refers="classes"), WORDS, "what the ids refer to: classes"),
        (ValueType("ids", ("sequence",), (None,), refers="vocabulary", vocabulary="tok-b"), WORDS, "tok-b given"),
        (ValueType("ids", ("sequence",), (None,), refers="vocabulary"), WORDS, "vocabulary: not said"),
        (PICTURE, ValueType("array", ("channel", "height", "width"), (1, None, None)), "channel axis is 3 where 1"),
        (PICTURE, ValueType("array", normalization="unit"), "normalization: imagenet given where unit"),
        (PICTURE, WORDS, "array given where ids"),
        (LABEL, ValueType("ids", classes=("dog", "cat")), "class names"),
    ],
)
def test_what_does_not_fit_says_why(given: ValueType, taken: ValueType, why: str) -> None:
    assert why in str(mismatch(given, taken))


def test_every_missing_or_wrong_value_is_named() -> None:
    takes = {"tokens": WORDS, "pixels": PICTURE, "attention": ValueType("mask", optional=True)}
    problems = check_connections({"tokens": LABEL}, takes)
    assert [p.split(":")[0] for p in problems] == ["tokens", "pixels"]
    assert check_connections({"tokens": WORDS, "pixels": PICTURE}, takes) == []


def test_a_type_that_makes_no_sense_is_refused() -> None:
    with pytest.raises(ValueTypeError, match="Unknown value type"):
        ValueType("cloud")
    with pytest.raises(ValueTypeError, match="1 sizes for the 2 axes"):
        ValueType("array", ("a", "b"), (1,))
    with pytest.raises(ValueTypeError, match="refer to"):
        ValueType("ids", refers="words")


def test_sequences_are_padded_and_images_stacked() -> None:
    types = {
        "tokens": ValueType("ids", ("sequence",), (None,), padding=9),
        "pixels": PICTURE,
        "caption": ValueType("text"),
    }
    examples = [
        {"tokens": [1, 2, 3], "pixels": np.zeros((3, 8, 8), np.float32), "caption": "one"},
        {"tokens": [4], "pixels": np.ones((3, 8, 8), np.float32), "caption": "two"},
    ]
    made = batch(examples, types)
    assert made["tokens"].tolist() == [[1, 2, 3], [4, 9, 9]]
    assert made["tokens_mask"].tolist() == [[True, True, True], [True, False, False]]
    assert made["pixels"].shape == (2, 3, 8, 8) and "pixels_mask" not in made
    assert made["caption"] == ["one", "two"]


def test_graphs_are_joined_with_their_links_renumbered() -> None:
    types = {
        "nodes": ValueType("array", ("node", "feature"), (None, 2)),
        "edges": ValueType("links", between="node"),
        "labels": ValueType("ids", ("node",), (None,), refers="classes"),
        "size": ValueType("array"),
    }
    first = {"nodes": torch.zeros(2, 2), "edges": [[0, 1], [1, 0]], "labels": [0, 1], "size": 2.0}
    second = {"nodes": torch.ones(3, 2), "edges": [[0, 2], [2, 1]], "labels": [1, 1, 0], "size": 3.0}
    made = batch([first, second], types)
    assert made["nodes"].shape == (5, 2) and made["labels"].tolist() == [0, 1, 1, 1, 0]
    assert made["edges"].tolist() == [[0, 1, 2, 4], [1, 0, 4, 3]]
    assert made["group"].tolist() == [0, 0, 1, 1, 1]
    assert made["size"].tolist() == [2.0, 3.0] and "nodes_mask" not in made


def test_examples_that_cannot_be_joined_say_why() -> None:
    graph = {"nodes": ValueType("array", ("node",), (None,)), "edges": ValueType("links", between="node")}
    with pytest.raises(ValueTypeError, match="not there"):
        batch([{"nodes": [1.0, 2.0], "edges": [[0], [2]]}], graph)
    with pytest.raises(ValueTypeError, match=r"\[2, links\]"):
        batch([{"nodes": [1.0], "edges": [0, 0]}], graph)
    with pytest.raises(ValueTypeError, match="no value has them"):
        batch([{"edges": [[0], [0]]}], {"edges": graph["edges"]})
    with pytest.raises(ValueTypeError, match="different ranks"):
        batch([{"a": [1.0]}, {"a": [[1.0]]}], {"a": ValueType("array")})
    with pytest.raises(ValueTypeError, match="at least one example"):
        batch([], graph)


def test_a_new_type_brings_its_own_batching() -> None:
    register_kind("molecule", lambda values, kind: ("+".join(values), None))
    try:
        assert batch([{"m": "H2"}, {"m": "O"}], {"m": ValueType("molecule")}) == {"m": "H2+O"}
        with pytest.raises(ValueTypeError, match="already registered"):
            register_kind("molecule", lambda values, kind: (values, None))
    finally:
        unregister_kind("molecule")
