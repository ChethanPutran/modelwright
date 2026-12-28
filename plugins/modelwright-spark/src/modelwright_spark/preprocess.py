"""The PySpark engine of text preprocessing (D23 §10.1, phase 6): the same steps as ``preprocess.preprocess``, run as
Spark jobs, in a local Spark inside the worker (``local[N]``) or on a Spark cluster (``SparkOptions.master``).

Each document is cleaned and filtered by the same functions as the single-process engine (``screen``, ``document``,
``chunk_rows``). Where the engines differ:

- **Near duplicates:** MinHash with LSH banding, as in ``NearDuplicateFilter``, but compared pairwise inside each
  bucket: a document is dropped when an earlier one (in input order) is at least ``dedup_threshold`` similar, whether
  or not that earlier one was kept. The single-process filter compares only with kept documents, so a chain
  A ~ B ~ C (A and C not similar) keeps A and C there and only A here.
- **Splits:** the held-out documents are picked by a seeded hash of each document's position, not by
  ``random.shuffle``; the counts are the same (``held_out_counts``).

The driver writes the output files (train.jsonl, validation.jsonl, test.jsonl, stats.json), so the output directory
must be writable by the worker; on a cluster, the input files must be readable by the executors at the same path.

It comes with the ``modelwright-spark`` plugin (which brings PySpark) and needs Java 17 or later; a step using it runs
in the ``spark`` compute environment (the plugin registers the rule in ``compute/environments.py``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sys
import threading
import zlib
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend.core.engines.ml.modalities.text.preprocess import (
    WORD_RE,
    PreprocessOptions,
    PreprocessStats,
    Screened,
    check_held_out,
    chunk_rows,
    content_digest,
    document,
    held_out_counts,
    nothing_kept,
    screen,
)
from backend.core.engines.ml.runtime.records import SPLIT_FILES, _read_file, data_files, load_records, write_jsonl

if TYPE_CHECKING:
    from pyspark import RDD, SparkContext
    from pyspark.sql import SparkSession

logger = logging.getLogger(__name__)

ENGINE = "pyspark"
LOCAL_MASTER = "local"
MONITOR_SECONDS = 2.0  # how often the job's task progress is reported (and a stop request noticed)
SHINGLE_WORDS = 5
NUM_PERM = 64
BANDS = 16
_PARTITION_BYTES = 32 * 1024 * 1024  # a JSON-lines file is split into partitions of about this size

# One Spark session per process: a second step would get the first one's session (and its settings), and stopping
# it would end both. Spark steps in one process therefore run one at a time.
_SESSION_LOCK = threading.Lock()


class SparkUnavailableError(RuntimeError):
    """PySpark or Java is missing where the step runs."""


@dataclass
class SparkOptions:
    """Where and with what the Spark jobs run."""

    master: str = ""  # empty: local[cores] inside this process; else a cluster URL (spark://, yarn, k8s://)
    cores: int = 0  # local mode: worker threads (0 = all cores)
    memory_gb: float = 0  # driver memory (0 = Spark's default)
    conf: dict[str, str] = field(default_factory=dict)

    def master_url(self) -> str:
        if self.master:
            return self.master
        return f"{LOCAL_MASTER}[{self.cores or '*'}]"


def check_available() -> None:
    """Raise ``SparkUnavailableError`` with what to install when PySpark or Java is missing."""
    try:
        import pyspark
    except ImportError as exc:
        raise SparkUnavailableError(
            "The PySpark engine needs PySpark in the worker's environment: install the modelwright-spark plugin "
            "(cd backend && uv sync --extra plugin-spark, with your other extras) or run the step on a unit of the spark environment"
        ) from exc
    java_home = os.environ.get("JAVA_HOME")
    if not (java_home and (Path(java_home) / "bin" / "java").exists()) and shutil.which("java") is None:
        raise SparkUnavailableError("The PySpark engine needs Java 17 or later (java on PATH or JAVA_HOME)")


def spark_session(options: SparkOptions, app_name: str) -> SparkSession:
    check_available()
    from pyspark.sql import SparkSession

    # The executors' Python must be this interpreter (same version and the backend package), not the system one.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    builder = (
        SparkSession.builder.master(options.master_url())
        .appName(app_name)
        .config("spark.ui.enabled", "false")
        .config("spark.pyspark.python", os.environ["PYSPARK_PYTHON"])
    )
    if options.memory_gb > 0:
        builder = builder.config("spark.driver.memory", f"{max(1, round(options.memory_gb * 1024))}m")
    for key, value in options.conf.items():
        builder = builder.config(key, value)
    return builder.getOrCreate()


class _Monitor(threading.Thread):
    """Reports the running Spark job's task progress and cancels it when ``report`` raises (a stop request)."""

    def __init__(self, sc: SparkContext, report: Callable[[float, str], None]) -> None:
        super().__init__(name="spark-progress", daemon=True)
        self.sc = sc
        self.report = report
        self.stopping = threading.Event()
        self.error: BaseException | None = None
        self.phase = ("Starting Spark", 0.0, 0.0)

    def enter(self, message: str, low: float, high: float) -> None:
        """A new phase from ``low`` to ``high`` percent; raises a stop request seen by the monitor."""
        if self.error is not None:
            raise self.error
        self.phase = (message, low, high)
        self.report(low, message)

    def run(self) -> None:
        while not self.stopping.wait(MONITOR_SECONDS):
            message, low, high = self.phase
            tracker = self.sc.statusTracker()
            done = total = 0
            for stage_id in tracker.getActiveStageIds():
                info = tracker.getStageInfo(stage_id)
                if info is not None:
                    done += info.numCompletedTasks
                    total += info.numTasks
            share = done / total if total else 0.0
            try:
                self.report(low + (high - low) * share, f"{message} ({done}/{total} Spark tasks)" if total else message)
            except RuntimeError as exc:  # a stop request (the engine's StepStopped is one): cancel the Spark jobs
                self.error = exc
                self._cancel()
                return

    def _cancel(self) -> None:
        """Cancels the running jobs until the step has ended: one that was about to start must not run to its end."""
        self.sc.cancelAllJobs()
        while not self.stopping.wait(MONITOR_SECONDS):
            self.sc.cancelAllJobs()

    def raise_stop(self, exc: BaseException) -> None:
        """A Spark action failed: re-raise the stop request that cancelled it, if that is what happened."""
        if self.error is not None:
            raise self.error from exc


def _stable_hash(text: str) -> int:
    """A string hash that is the same in every Python worker (``hash`` is salted per process)."""
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def shingles(text: str, n: int = SHINGLE_WORDS) -> frozenset[int]:
    words = WORD_RE.findall(text.lower())
    if len(words) < n:
        return frozenset({_stable_hash(" ".join(words))})
    return frozenset(_stable_hash(" ".join(words[i : i + n])) for i in range(len(words) - n + 1))


def _seeds() -> list[int]:
    import random

    rng = random.Random(1234)
    return [rng.getrandbits(32) for _ in range(NUM_PERM)]


def band_keys(sh: frozenset[int], seeds: list[int]) -> list[tuple[int, tuple[int, ...]]]:
    signature = tuple(min((s ^ seed) & 0xFFFFFFFF for s in sh) for seed in seeds)
    rows = NUM_PERM // BANDS
    return [(b, signature[b * rows : (b + 1) * rows]) for b in range(BANDS)]


def later_duplicates(members: Iterable[tuple[int, frozenset[int]]], threshold: float) -> Iterator[int]:
    """The positions in one LSH bucket that are at least ``threshold`` similar (Jaccard) to an earlier one."""
    ordered = sorted(members, key=lambda m: m[0])
    for j in range(1, len(ordered)):
        pos, sh = ordered[j]
        for _, earlier in ordered[:j]:
            inter = len(sh & earlier)
            if inter and inter / len(sh | earlier) >= threshold:
                yield pos
                break


def _split_rank(seed: int, position: int) -> int:
    return zlib.crc32(f"{seed}:{position}".encode())


def _read_input(sc: SparkContext, input_path: str) -> RDD[dict[str, Any]]:
    """The input records in ``load_records`` order. JSON-lines files are split across partitions; other files are
    read whole by one task each; s3:// and hf:// inputs are read by the driver."""
    if input_path.startswith(("s3://", "hf://")):
        return sc.parallelize(load_records(input_path))
    parts = []
    for path in data_files(input_path):
        if path.suffix.lower() == ".jsonl":
            partitions = max(1, path.stat().st_size // _PARTITION_BYTES + 1)
            lines = sc.textFile(str(path.resolve()), minPartitions=partitions)
            parts.append(lines.map(str.strip).filter(bool).map(_json_record))
        else:
            parts.append(sc.parallelize([str(path.resolve())], 1).flatMap(lambda p: list(_read_file(Path(p)))))
    return parts[0] if len(parts) == 1 else sc.union(parts)


def _json_record(line: str) -> dict[str, Any]:
    item = json.loads(line)
    return item if isinstance(item, dict) else {"content": str(item)}


def _in_split(name: str, row: tuple[str, Any, dict[str, Any]]) -> bool:
    return row[0] == name


def _tally(screened: Screened) -> dict[str, int]:
    found = {"input_documents": 1, "input_characters": screened.input_characters, "truncated": int(screened.truncated)}
    if screened.rejected:
        found[screened.rejected] = 1
    return found


def _add(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    out = dict(a)
    for key, value in b.items():
        out[key] = out.get(key, 0) + value
    return out


def preprocess_spark(
    input_path: str,
    output_dir: Path,
    opts: PreprocessOptions,
    spark: SparkOptions | None = None,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """``preprocess`` with Spark; the same output files and result keys, plus ``engine`` and ``spark_master``."""
    report = report or (lambda p, m: None)
    spark = spark or SparkOptions()
    check_held_out(opts)
    with _SESSION_LOCK:
        report(2, f"Starting Spark ({spark.master_url()})")
        session = spark_session(spark, f"modelwright-preprocessing-{output_dir.name}")
        monitor = _Monitor(session.sparkContext, report)
        monitor.start()
        try:
            return _run(session.sparkContext, input_path, output_dir, opts, spark, monitor)
        except Exception as exc:
            monitor.raise_stop(exc)
            raise
        finally:
            monitor.stopping.set()
            monitor.join()
            session.stop()


def _run(
    sc: SparkContext, input_path: str, output_dir: Path, opts: PreprocessOptions, spark: SparkOptions, monitor: _Monitor
) -> dict[str, Any]:
    stats = PreprocessStats()
    monitor.enter(f"Cleaning documents from {input_path}", 5, 40)
    indexed = _read_input(sc, input_path).zipWithIndex()  # (record, position in input order)
    screened = indexed.map(lambda rp: (rp[1], rp[0], screen(rp[0], opts))).cache()
    tally = screened.map(lambda t: _tally(t[2])).fold({}, _add)
    for key, value in tally.items():
        setattr(stats, key, value)
    if not stats.input_documents:
        raise ValueError(f"No documents found in {input_path}")

    monitor.enter("Removing exact duplicates", 40, 55)
    passed = screened.filter(lambda t: t[2].rejected is None).map(
        lambda t: (content_digest(t[2].text), (t[0], t[1], t[2].text))
    )
    unique = passed.reduceByKey(lambda a, b: a if a[0] <= b[0] else b).map(lambda kv: (kv[1][0], (kv[0], *kv[1][1:])))
    unique = unique.cache()  # position → (digest, record, text)
    passed_count = passed.count()
    unique_count = unique.count()
    stats.exact_duplicates = passed_count - unique_count

    kept = unique
    if 0 < opts.dedup_threshold < 1 and unique_count > 1:
        monitor.enter("Removing near duplicates", 55, 70)
        seeds = _seeds()
        threshold = opts.dedup_threshold
        signed = unique.map(lambda pv: (pv[0], shingles(pv[1][2])))
        buckets = signed.flatMap(lambda ps: [(key, ps) for key in band_keys(ps[1], seeds)]).groupByKey()
        dropped = buckets.flatMap(lambda kv: later_duplicates(kv[1], threshold)).distinct().map(lambda p: (p, None))
        kept = unique.subtractByKey(dropped)
    docs = kept.map(lambda pv: (pv[0], document(pv[1][1], pv[1][2], pv[1][0], opts))).cache()
    stats.kept_documents = docs.count()
    stats.near_duplicates = unique_count - stats.kept_documents
    if not stats.kept_documents:
        raise ValueError(nothing_kept(stats))
    stats.sources = {
        str(k): int(v) for k, v in docs.map(lambda pd: str(pd[1]["source"] or "unknown")).countByValue().items()
    }

    monitor.enter("Chunking and splitting train/validation/test", 70, 80)
    counts = held_out_counts(stats.kept_documents, opts)
    seed = opts.seed
    ranked = docs.sortBy(lambda pd: (_split_rank(seed, pd[0]), pd[0])).zipWithIndex()

    def split_of(rank: int) -> str:
        if rank < counts["validation"]:
            return "validation"
        return "test" if rank < counts["validation"] + counts["test"] else "train"

    rows = ranked.flatMap(
        lambda pdr: [(split_of(pdr[1]), (pdr[0][0], row["chunk"]), row) for row in chunk_rows(pdr[0][1], opts)]
    ).cache()
    stats.output_characters = rows.map(lambda r: len(r[2]["content"])).sum() if stats.kept_documents else 0

    names = ["train", "validation", *(["test"] if opts.test_split > 0 else [])]
    output_dir.mkdir(parents=True, exist_ok=True)
    samples: list[str] = []
    for i, name in enumerate(names):
        monitor.enter(f"Writing {SPLIT_FILES[name]}", 80 + 5 * i, 85 + 5 * i)
        part = rows.filter(partial(_in_split, name)).sortBy(lambda r: r[1]).map(lambda r: r[2])
        written = write_jsonl(part.toLocalIterator(), output_dir / SPLIT_FILES[name])
        setattr(stats, f"{name}_chunks", written)
        if name == "train":
            samples = [r["content"][:300] for r in part.take(3)]

    summary = {"options": asdict(opts), "engine": ENGINE, "spark_master": spark.master_url(), "stats": asdict(stats)}
    (output_dir / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    monitor.enter(
        f"Wrote {stats.train_chunks} train / {stats.validation_chunks} validation"
        + (f" / {stats.test_chunks} test" if "test" in names else "")
        + " chunks",
        95,
        95,
    )
    return {
        "output_path": str(output_dir),
        "train_path": str(output_dir / SPLIT_FILES["train"]),
        "validation_path": str(output_dir / SPLIT_FILES["validation"]),
        **({"test_path": str(output_dir / SPLIT_FILES["test"])} if "test" in names else {}),
        "stats": asdict(stats),
        "samples": samples,
        "engine": ENGINE,
        "spark_master": spark.master_url(),
    }
