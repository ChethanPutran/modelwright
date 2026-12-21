"""BLEU-4 and CIDEr in plain Python (D24 phase 4): hand-computed values and the properties the scores must have."""

from __future__ import annotations

import math

import pytest

from backend.core.engines.ml.evaluation.captioning import bleu, cider, tokens


def test_tokens_ignore_case_and_punctuation() -> None:
    assert tokens("A red, SQUARE!  (2 of them)") == ["a", "red", "square", "2", "of", "them"]


def test_bleu_of_an_identical_caption_is_one_and_of_a_disjoint_one_is_zero() -> None:
    refs = [["the cat sat on the mat"], ["a dog runs in the park"]]
    assert bleu(refs, ["The cat sat on the mat.", "a dog runs in the park"]) == pytest.approx(1.0)
    assert bleu(refs, ["purple elephants", "never seen"]) == 0.0


def test_bleu_matches_the_hand_computed_precisions_and_brevity_penalty() -> None:
    refs = [["the cat sat on the mat"]]
    # precisions 5/6, 3/5, 2/4, 1/3: the geometric mean of their product 1/12; equal lengths, no penalty
    assert bleu(refs, ["the cat sat on a mat"]) == pytest.approx((1 / 12) ** 0.25)
    # a prefix is perfectly precise but short: only the brevity penalty exp(1 - 6/5) applies
    assert bleu(refs, ["the cat sat on the"]) == pytest.approx(math.exp(1 - 6 / 5))


def test_bleu_clips_repeated_words_and_uses_the_closest_reference() -> None:
    # "the" appears once in the reference, so only one of the four "the" counts: precision 1/4 (the lengths 4 vs 2 need no penalty)
    assert bleu([["the cat"]], ["the the the the"], max_n=1) == pytest.approx(0.25)
    short, long = ["a red square on table"], ["a very large and bright red square on a table"]
    assert bleu([short + long], ["a red square on table"]) == pytest.approx(1.0)  # the closest reference: no penalty
    assert bleu([long], ["a red square"]) == 0.0  # fewer than four words: no 4-grams to match (unsmoothed BLEU-4)


def test_bleu_needs_one_hypothesis_per_reference_list() -> None:
    with pytest.raises(ValueError, match="Each hypothesis"):
        bleu([["a b c d"]], [])


CORPUS = [
    ["a red square on the table", "the red square lies on a table"],
    ["a blue circle in the grass", "a blue circle on green grass"],
    ["a green triangle on the road", "the green triangle stands on a road"],
]


def test_cider_is_highest_for_the_reference_and_zero_for_nothing_in_common() -> None:
    perfect = cider(CORPUS, [refs[0] for refs in CORPUS])
    assert perfect > 4  # the other reference of each image shares part of the caption, so below 10
    assert cider(CORPUS, ["purple dragon flies away quickly", "x y z w v", "nothing at all here today"]) == 0.0
    assert cider(CORPUS, ["a red square on a table", "a blue circle in the grass", "a green triangle on a road"]) > 4


def test_cider_weighs_rare_words_over_words_every_caption_has() -> None:
    corpus = [["a red square on the table"], ["a blue circle on the table"], ["a green star on the table"]]
    right_object = cider(corpus, ["a red square", "a blue circle", "a green star"])
    only_common = cider(corpus, ["on the table", "on the table", "on the table"])
    assert right_object > only_common == 0.0  # "on the table" is in every image's references: idf 0


def test_cider_penalises_a_very_different_length_and_does_not_reward_repeats() -> None:
    corpus = [["a red square on the table"], ["a blue circle on the grass"], ["a green star in the sky"]]
    exact = cider(corpus, ["a red square on the table", "a blue circle on the grass", "a green star in the sky"])
    padded = cider(
        corpus,
        [
            h + " and more words " * 4
            for h in ("a red square on the table", "a blue circle on the grass", "a green star in the sky")
        ],
    )
    assert exact > padded > 0
    assert cider(corpus, ["red " * 12, "blue " * 12, "green " * 12]) < exact
