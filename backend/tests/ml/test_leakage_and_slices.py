"""Leakage detection (exact, near-duplicate, group) and evaluation slices, on tiny synthetic data (ISS-0112)."""

from __future__ import annotations

import csv
from pathlib import Path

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
