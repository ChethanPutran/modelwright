"""D24 phase 6b: the PySpark engine of image-caption cleaning (the modelwright-spark plugin) gives the single-process
engine's output, only for the data types that support it, and runs in the spark environment. Needs PySpark and Java;
skipped without them."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from first_party_plugins import registered, spark_ready, use

from backend.core.engines.ml import processing_engines
from backend.core.engines.ml.modalities import get_modality
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from backend.core.pipeline.compute.environments import environment_of

from .test_image_text import _dataset, _image, _messy

pytestmark = pytest.mark.skipif(not spark_ready(), reason="needs Java and PySpark (the modelwright-spark plugin)")
use("modelwright-spark")
from modelwright_spark import featurize as featurize_spark
from modelwright_spark import preprocess as ps


@pytest.fixture(autouse=True)
def spark_plugin() -> Iterator[None]:
    with registered("modelwright-spark"):
        yield


def _clean(dataset: Path, out: Path, engine: str) -> dict:
    config = FeaturizeConfig(modality="image_text", engine=engine, spark_cores=2, validation_split=0.5, seed=3)
    if engine == processing_engines.DEFAULT_ENGINE:
        featurize = get_modality("image_text").require("featurize")
    else:
        featurize = processing_engines.featurizer(engine, "image_text")
    return featurize(str(dataset), out, config, report=lambda p, m: None)


def _many(root: Path) -> Path:
    """Forty rows over twelve images: repeats, whitespace, empty captions, a missing and a broken image."""
    rows = []
    for n in range(12):
        _image(root / "images" / f"{n}.png", (n * 20, 10, 200 - n * 10))
    (root / "images" / "broken.png").write_bytes(b"not an image")
    for n in range(40):
        rows.append({"image": f"images/{n % 12}.png", "caption": f"  caption {n % 17}\n here ", "source": f"s{n % 3}"})
    rows += [
        {"image": "images/gone.png", "caption": "missing"},
        {"image": "images/broken.png", "caption": "broken"},
        {"image": "images/0.png", "caption": ""},
    ]
    return _dataset(root, rows)


@pytest.mark.parametrize("build", [_messy, _many])
def test_spark_writes_exactly_what_the_single_process_engine_writes(tmp_path: Path, build) -> None:
    dataset = build(tmp_path / "pairs")
    pandas = _clean(dataset, tmp_path / "pandas", "pandas")
    spark = _clean(dataset, tmp_path / "spark", "pyspark")
    assert (tmp_path / "spark" / "manifest.jsonl").read_bytes() == (tmp_path / "pandas" / "manifest.jsonl").read_bytes()
    assert spark["stats"] == pandas["stats"] and spark["summary"] == pandas["summary"]
    assert sorted(p.name for p in (tmp_path / "spark" / "images").iterdir()) == sorted(
        p.name for p in (tmp_path / "pandas" / "images").iterdir()
    )
    assert spark["engine"] == "pyspark" and spark["spark_master"] == "local[2]"
    assert not list((tmp_path / "spark" / "images").glob("*.part"))


def test_spark_counts_what_it_drops_and_refuses_an_empty_result(tmp_path: Path) -> None:
    dropped = _clean(_messy(tmp_path / "pairs"), tmp_path / "out", "pyspark")["stats"]["dropped"]
    assert dropped == {"duplicate": 1, "undecodable_image": 1, "missing_image": 2, "empty_caption": 1}
    only_bad = _dataset(tmp_path / "bad", [{"image": "images/none.png", "caption": "x"}])
    (tmp_path / "bad" / "images").mkdir()
    with pytest.raises(Exception, match="No usable pairs"):
        _clean(only_bad, tmp_path / "bad-out", "pyspark")


def test_spark_stops_when_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Stop(RuntimeError):
        pass

    monkeypatch.setattr(ps, "MONITOR_SECONDS", 0.05)

    def stopping(p: float, m: str) -> None:
        if m.startswith("Removing exact"):
            raise Stop("stopped")

    with pytest.raises(Stop):
        featurize_spark.clean_pairs_spark(
            str(_many(tmp_path / "pairs")), tmp_path / "out", spark=ps.SparkOptions(cores=2), report=stopping
        )


def test_only_image_text_has_a_spark_engine_and_it_runs_in_the_spark_environment() -> None:
    with pytest.raises(processing_engines.EngineUnavailableError, match="image_text"):
        processing_engines.featurizer("pyspark", "timeseries")
    assert environment_of("featurize", {"engine": "pyspark", "modality": "image_text"}) == "spark"
    assert environment_of("featurize", {"engine": "pandas"}) == "base"
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    featurize = next(s for s in stage_catalog() if s["id"] == "featurize")
    fields = {f["key"]: f for f in [*featurize["fields"], *featurize["advancedFields"]]}
    assert fields["engine"]["showWhen"] == {"modality": ["image_text"]}
    assert fields["spark_cores"]["showWhen"] == {"modality": ["image_text"], "engine": ["pyspark"]}


def test_a_spark_run_reads_like_the_other_engine_for_the_trainer(tmp_path: Path) -> None:
    from backend.core.engines.ml.modalities.image_text.data import read_pairs

    out = tmp_path / "out"
    _clean(_many(tmp_path / "pairs"), out, "pyspark")
    assert {p.split for p in read_pairs(out)} <= {"train", "validation"} and len(list(read_pairs(out))) > 5
    assert json.loads((out / "manifest.jsonl").read_text().splitlines()[0])["caption"].startswith("caption")
