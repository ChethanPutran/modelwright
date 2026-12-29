"""Agreement between labelers: Cohen's kappa and the items they disagree on.

Each labeler has at most one label per item (a new annotation replaces the labeler's earlier one). Cohen's kappa is
computed for every pair of labelers over the items both labelled; with more than two labelers the task's agreement is
the mean of the pairwise values (Light's kappa). A pair whose chance agreement is 1 (both always gave the same single
label) has no defined kappa and is left out. The rating uses Cicchetti's (1994) scale: below 0.40 poor, 0.40–0.59 fair,
0.60–0.74 good, 0.75 and above excellent.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import combinations
from typing import Any

METRIC = "cohen_kappa"
RATINGS = ((0.40, "poor"), (0.60, "fair"), (0.75, "good"))

# item id -> user id -> label
Labels = Mapping[str, Mapping[str, str]]


def labels_by_item(annotations: Iterable[tuple[str, str, str]]) -> dict[str, dict[str, str]]:
    """(item id, user id, label) triples, in creation order, as item -> user -> label (a later label wins)."""
    out: dict[str, dict[str, str]] = {}
    for item_id, user_id, label in annotations:
        out.setdefault(item_id, {})[user_id] = label
    return out


def cohen_kappa(first: list[str], second: list[str]) -> float | None:
    """Cohen's kappa of two raters' labels for the same items; None when it is undefined."""
    n = len(first)
    if n == 0 or n != len(second):
        return None
    observed = sum(1 for a, b in zip(first, second, strict=True) if a == b) / n
    count_a, count_b = Counter(first), Counter(second)
    expected = sum(count_a[label] * count_b[label] for label in count_a.keys() | count_b.keys()) / (n * n)
    if expected >= 1.0:
        return None
    return (observed - expected) / (1.0 - expected)


def rating(value: float) -> str:
    """Cicchetti's rating of a kappa value."""
    for limit, name in RATINGS:
        if value < limit:
            return name
    return "excellent"


def agreement(labels: Labels) -> dict[str, Any] | None:
    """``LabelingTaskAgreement`` over every pair of labelers with shared items, or None without one."""
    users = sorted({user for by_user in labels.values() for user in by_user})
    values = []
    for a, b in combinations(users, 2):
        shared = [by_user for by_user in labels.values() if a in by_user and b in by_user]
        kappa = cohen_kappa([s[a] for s in shared], [s[b] for s in shared])
        if kappa is not None:
            values.append(kappa)
    if not values:
        return None
    value = sum(values) / len(values)
    return {"metric": METRIC, "value": round(value, 4), "rating": rating(value)}


def disagreeing_items(labels: Labels) -> list[str]:
    """Ids of the items that were given more than one distinct label."""
    return [item for item, by_user in labels.items() if len(set(by_user.values())) > 1]


def resolve(by_user: Mapping[str, str], first_label: str, rule: str) -> str | None:
    """The label an item gets in a new dataset version: ``exclude`` drops items with conflicting labels, ``majority``
    takes the most common label (a tie drops the item) and ``first`` the label given first."""
    distinct = set(by_user.values())
    if len(distinct) == 1:
        return next(iter(distinct))
    if rule == "first":
        return first_label
    if rule == "majority":
        ranked = Counter(by_user.values()).most_common()
        return ranked[0][0] if ranked[0][1] > ranked[1][1] else None
    return None
