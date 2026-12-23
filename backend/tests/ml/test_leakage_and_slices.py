"""Leakage detection (exact, near-duplicate, group) and evaluation slices, on tiny synthetic data (ISS-0112)."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
from PIL import Image

from backend.core.engines.ml.evaluation import diagnostics, leakage, slices


def test_text_overlap_finds_exact_and_near_duplicates() -> None:
    train = [
        "The quick brown fox jumps over the lazy dog today.",
        "Totally different sentence about cooking pasta well.",
    ]
    test = [
        "the QUICK brown fox, jumps over the lazy dog today!",  # exact after normalising
        "The quick brown fox jumps over the lazy dog today again now.",  # near
        "A new unrelated line about trains and rivers here.",
    ]
    found = leakage.text_overlap(train, test, threshold=0.6)
    assert found == {"exact": [0], "near": [1]}


def test_hash_overlap_uses_hamming_distance() -> None:
    base = 0xF0F0F0F0F0F0F0F0
    near = base ^ 0b101  # 2 bits apart
    far = base ^ 0xFFFF
    found = leakage.hash_overlap([base, None], [base, near, far, None])
    assert found == {"exact": [0], "near": [1]}


def test_group_overlap_and_column_detection() -> None:
    assert leakage.group_column(["file", "Patient_ID", "camera"]) == "Patient_ID"
    assert leakage.group_overlap(["a", "b", None], ["b", "c", ""]) == ["b"]


def test_leakage_check_shape() -> None:
    passed = leakage.leakage_check("m", {"exact": [], "near": []})
    assert passed["status"] == "passed" and passed["duplicates"] == 0
    failed = leakage.leakage_check("m", {"exact": [0], "near": [1]}, ["p1"], ["x.png", "y.png"])
    assert failed["status"] == "failed" and failed["duplicates"] == 2 and failed["examples"] == ["x.png", "y.png"]


def test_classification_slices_by_class_and_metadata() -> None:
    true = ["a"] * 6 + ["b"] * 6
    pred = ["a"] * 6 + ["b"] * 3 + ["a"] * 3
    camera = ["x"] * 6 + ["y"] * 6
    rows = slices.classification_slices(true, pred, {"camera": camera, "id": [str(i) for i in range(12)]})
    names = {s["name"]: s for s in rows}
    assert set(names) == {"Class: a", "Class: b", "camera: x", "camera: y"}  # 'id' has too many values
    assert names["camera: y"]["metrics"]["accuracy"] == 0.5 and names["camera: y"]["status"] == "below_target"
    assert names["camera: x"]["delta_vs_overall"]["accuracy"] > 0 and names["camera: x"]["status"] == "meets_target"
    assert rows[0]["name"] in ("camera: y", "Class: b")  # worst first


def _stripes(path: Path, seed: int) -> None:
    img = Image.new("L", (32, 32))
    img.putdata([(x * 7 + seed * 53 * (y % 3)) % 256 for y in range(32) for x in range(32)])
    img.save(path)


def test_image_diagnostics_flags_a_train_test_twin_and_shared_group(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    root.mkdir()
    names = []
    for i in range(6):
        _stripes(root / f"img{i}.png", i)
        names.append(f"img{i}.png")
    twin = root / "twin.png"
    (root / "img0.png").replace(root / "img0_tmp.png")
    (root / "img0_tmp.png").replace(root / "img0.png")
    twin.write_bytes((root / "img0.png").read_bytes())
    names.append("twin.png")
    with (root / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "label", "camera", "patient"])
        writer.writeheader()
        for i, n in enumerate(names):
            writer.writerow({"file": n, "label": "a", "camera": "x" if i % 2 else "y", "patient": f"p{i % 3}"})
    train, test = names[:6], ["twin.png", *names[1:3]]
    result = diagnostics.image_diagnostics(root, test, ["a"] * 3, ["a", "a", "a"], root, train)
    check = result["leakage_check"]
    assert check["status"] == "failed" and check["exact"] >= 1 and check["shared_groups"] >= 1
    assert "twin.png" in check["examples"]
    clean = diagnostics.image_diagnostics(root, ["img3.png"], ["a"], ["a"], root, [])
    assert clean["leakage_check"]["status"] == "not_run"


def test_dataset_explorer_reports_split_leakage_of_an_image_folder(tmp_path: Path) -> None:
    from backend.core.engines.datasets import explorer

    root = tmp_path / "ds"
    root.mkdir()
    rows = []
    for i, split in enumerate(["train", "train", "test"]):
        _stripes(root / f"{i}.png", 0 if split == "test" else i + 1)
        rows.append({"file": f"{i}.png", "split": split, "label": "a"})
    (root / "1.png").write_bytes((root / "2.png").read_bytes())  # a train image equal to the test one
    with (root / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "split", "label"])
        writer.writeheader()
        writer.writerows(rows)
    found = explorer._split_leakage_checks({"path": str(root), "kind": "image_folder"})
    assert found and found[0]["count"] == 1


def _reviews(rows: list[tuple[float, str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["f0", "review", "patient_id", "label"])


TRAIN_ROWS = [
    (0.1, "The battery lasted the whole trip and charged quickly every single night", "p1", "good"),
    (0.2, "Screen cracked after a week and support never answered my emails at all", "p2", "bad"),
    (0.3, "Light, quiet and the keyboard feels great for long writing sessions daily", "p3", "good"),
]


def test_table_diagnostics_flag_copied_rows_near_copied_text_and_shared_groups() -> None:
    train = _reviews(TRAIN_ROWS)
    test = _reviews(
        [
            (0.1, "A different text entirely about a phone that arrived late in the post box", "p9", "good"),  # same f0
            (
                0.7,
                "the battery lasted the whole trip and charged quickly every single night!",
                "p8",
                "good",
            ),  # same text
            (
                0.8,
                "Screen cracked after a week and support never answered my emails at all, sadly",
                "p7",
                "bad",
            ),  # near
            (
                0.9,
                "Fans spin loudly under load but the display colours are accurate enough",
                "p3",
                "bad",
            ),  # shared group
            (1.0, "Arrived on time, works as described, nothing more to add about this laptop", "p6", "good"),
        ]
    )
    true = test["label"].tolist()
    found = diagnostics.table_diagnostics(test, list(range(5)), true, true, train, ["f0"], ["label"])
    check = found["leakage_check"]
    assert check["status"] == "failed" and check["exact"] == 2 and check["near"] == 1 and check["shared_groups"] == 1
    assert check["examples"] == ["row 0", "row 1", "row 2"]
    assert "the same feature values" in check["method"] and "review" in check["method"]


def test_table_diagnostics_slice_by_category_and_text_length() -> None:
    rows = [(float(i), "word " * (5 + i), "east" if i % 2 else "west", "good" if i % 3 else "bad") for i in range(30)]
    test = _reviews(rows).rename(columns={"patient_id": "region"})
    true = test["label"].tolist()
    pred = ["good"] * 30  # wrong on every "bad" row
    names = {
        s["name"]
        for s in diagnostics.table_diagnostics(test, list(range(30)), true, pred, None, ["f0"], ["label"])["slices"]
    }
    assert {"Class: bad", "region: east", "region: west", "review length: short", "review length: long"} <= names
    assert not any(n.startswith(("f0", "label")) for n in names)  # an identifier-like column and the target are not


def test_without_training_rows_the_check_says_why(tmp_path: Path) -> None:
    test = _reviews(TRAIN_ROWS)
    found = diagnostics.table_diagnostics(test, [0, 1, 2], ["good"] * 3, ["good"] * 3, None, ["f0"], ["label"])
    assert found["leakage_check"]["status"] == "not_run"
    assert (
        diagnostics.training_table(test, tmp_path / "x.csv", {"dataset_path": str(tmp_path / "gone.csv")}, None) is None
    )


def test_training_table_is_the_other_rows_or_the_training_split(tmp_path: Path) -> None:
    from backend.core.engines.ml.modalities.data import split_indices

    frame = pd.DataFrame({"f0": range(10), "label": ["a", "b"] * 5})
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    assert diagnostics.training_table(frame, path, {}, [0, 1])["f0"].tolist() == list(range(2, 10))
    trained = {"dataset_path": str(path), "dataset_rows": 10, "validation_split": 0.2, "seed": 3}
    assert len(diagnostics.training_table(frame, path, trained, None)) == 10  # the training table scored whole
    other = tmp_path / "other.csv"
    frame.head(4).to_csv(other, index=False)
    _, train_idx = split_indices(10, 0.2, 3)
    assert sorted(diagnostics.training_table(frame.head(4), other, trained, None)["f0"]) == sorted(train_idx.tolist())
