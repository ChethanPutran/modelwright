"""The PySpark engine of image-caption cleaning (D24 phase 6b, D23 §10.1): the same steps and the same output as
``backend.core.engines.ml.modalities.image_text.featurize.clean_pairs``, run as Spark jobs, in a local Spark inside the worker (``local[N]``) or on a Spark cluster.

Each row is cleaned by the functions of the single-process engine (``normalise_caption``, ``store_image``,
``split_of``, ``manifest_line``): empty captions, missing and undecodable images are dropped and counted, images are
stored under their content hash (written whole, then moved into place, so parallel partitions may store one picture),
and the first of several identical (image, caption) pairs in manifest order is kept. The driver writes the manifest in
input order, so the output is the single-process engine's byte for byte.

The image files must be readable by the executors at the same path (always true in local mode), and the output folder
writable by them. Part of the ``modelwright-spark`` plugin; it needs Java 17 or later, and a step using it runs in the
``spark`` compute environment."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities.image_text.data import (
    IMAGES_DIR,
    MANIFEST,
    PairError,
    accepts,
    image_file,
    read_rows,
)
from backend.core.engines.ml.modalities.image_text.featurize import (
    manifest_line,
    normalise_caption,
    split_of,
    store_image,
)
from modelwright_spark.preprocess import (
    _SESSION_LOCK,
    SparkOptions,
    _Monitor,
    spark_session,
)

logger = logging.getLogger(__name__)

ENGINE = "pyspark"
SLICES_PER_CORE = 4
Cleaned = tuple[
    int, str, Any
]  # (position, "ok" or the reason the row was dropped, ok: (name, w, h, caption, split, row))


def _clean_partition(
    rows: Iterable[tuple[int, dict[str, Any]]],
    root: str,
    images: str,
    max_image_side: int,
    max_caption_chars: int,
    validation_split: float,
    seed: int,
) -> Iterator[Cleaned]:
    """The per-row steps of ``clean_pairs`` for one partition (a picture used twice in it is decoded once)."""
    stored: dict[Path, tuple[str, int, int] | None] = {}
    base = Path(root)
    for position, row in rows:
        caption = normalise_caption(row.get("caption"), max_caption_chars)
        if not caption:
            yield position, "empty_caption", None
            continue
        source = image_file(base, row.get("image"))
        if source is None:
            yield position, "missing_image", None
            continue
        if source not in stored:
            stored[source] = store_image(source, Path(images), max_image_side)
        result = stored[source]
        if result is None:
            yield position, "undecodable_image", None
            continue
        name, width, height = result
        split = str(row.get("split") or "") or split_of(name, validation_split, seed)
        yield position, "ok", (name, width, height, caption, split, row)


def clean_pairs_spark(
    dataset_path: str,
    output_dir: Path,
    *,
    max_image_side: int = 512,
    max_caption_chars: int = 500,
    validation_split: float = 0.1,
    seed: int = 0,
    spark: SparkOptions | None = None,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """``clean_pairs`` with Spark; the same output files and result keys, plus ``engine`` and ``spark_master``."""
    report = report or (lambda p, m: None)
    spark = spark or SparkOptions()
    root = Path(dataset_path)
    if not accepts(root):
        raise PairError(
            f"Not an image-text dataset: {root} (a folder with {IMAGES_DIR}/ and {MANIFEST})"
        )
    rows = [(position, row) for position, (_, row) in enumerate(read_rows(root))]
    images = output_dir / IMAGES_DIR
    images.mkdir(parents=True, exist_ok=True)
    with _SESSION_LOCK:
        report(2, f"Starting Spark ({spark.master_url()})")
        session = spark_session(spark, f"modelwright-captions-{output_dir.name}")
        monitor = _Monitor(session.sparkContext, report)
        monitor.start()
        try:
            return _run(
                session.sparkContext,
                rows,
                root,
                output_dir,
                spark,
                monitor,
                max_image_side,
                max_caption_chars,
                validation_split,
                seed,
            )
        except Exception as exc:
            monitor.raise_stop(exc)
            raise
        finally:
            monitor.stopping.set()
            monitor.join()
            session.stop()


def _run(
    sc: Any,
    rows: list[tuple[int, dict[str, Any]]],
    root: Path,
    output_dir: Path,
    spark: SparkOptions,
    monitor: _Monitor,
    max_image_side: int,
    max_caption_chars: int,
    validation_split: float,
    seed: int,
) -> dict[str, Any]:
    monitor.enter(f"Cleaning {len(rows):,} pairs", 5, 70)
    clean = partial(
        _clean_partition,
        root=str(root),
        images=str(output_dir / IMAGES_DIR),
        max_image_side=max_image_side,
        max_caption_chars=max_caption_chars,
        validation_split=validation_split,
        seed=seed,
    )
    slices = max(1, min(len(rows), sc.defaultParallelism * SLICES_PER_CORE))
    cleaned = sc.parallelize(rows, slices).mapPartitions(clean).cache()
    tally = Counter(cleaned.map(lambda c: c[1]).countByValue())

    monitor.enter("Removing exact duplicates", 70, 85)
    ok = cleaned.filter(lambda c: c[1] == "ok")
    # the earliest row of each (image, caption) wins, as in the single-process engine
    unique = (
        ok.map(lambda c: ((c[2][0], c[2][3]), c))
        .reduceByKey(lambda a, b: a if a[0] <= b[0] else b)
        .values()
    )
    kept = sorted(unique.collect(), key=lambda c: c[0])
    dropped = Counter({k: v for k, v in tally.items() if k != "ok"})
    duplicates = tally.get("ok", 0) - len(kept)
    if duplicates:
        dropped["duplicate"] = duplicates

    monitor.enter("Writing the manifest", 85, 98)
    splits: Counter[str] = Counter()
    images_used: set[str] = set()
    chars = 0
    with (output_dir / MANIFEST).open("w", encoding="utf-8") as manifest:
        for _, _, (name, width, height, caption, split, row) in kept:
            manifest.write(manifest_line(name, caption, split, row, width, height))
            splits[split] += 1
            images_used.add(name)
            chars += len(caption)
    pairs = sum(splits.values())
    if not pairs:
        raise PairError(
            f"No usable pairs in {root.name}: {dict(dropped) or 'the manifest is empty'}"
        )
    stats = {
        "pairs": pairs,
        "images": len(images_used),
        "splits": dict(splits),
        "dropped": dict(dropped),
        "mean_caption_chars": round(chars / pairs, 1),
        "max_image_side": max_image_side,
    }
    lost = sum(dropped.values())
    summary = f"{pairs} pairs of {len(images_used)} images"
    return {
        "output_path": str(output_dir),
        "stats": stats,
        "summary": f"{summary} ({lost} rows dropped)" if lost else summary,
        "engine": ENGINE,
        "spark_master": spark.master_url(),
    }
