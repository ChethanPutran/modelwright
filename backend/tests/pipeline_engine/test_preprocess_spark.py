"""D23 phase 6: the PySpark engine of text preprocessing (the modelwright-spark plugin) gives the single-process
engine's output, honours a stop request, and runs in the spark environment; without the plugin there is no such
engine. The Spark runs need PySpark and Java and are skipped without them."""

from __future__ import annotations

import json
import random
import shutil
import string
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from first_party_plugins import registered, spark_ready, use

from backend.core.engines.ml import processing_engines
from backend.core.engines.ml.modalities.text.preprocess import PreprocessOptions, preprocess
from backend.core.pipeline.compute import environments
from backend.core.pipeline.engine.handlers.base_handler import StepStopped

use("modelwright-spark")
from modelwright_spark import preprocess as ps  # the plugin's sources are on the path from here

ENGLISH = (
    "The river valley was settled by farmers who grew wheat and barley along the banks. Over many centuries the "
    "villages grew into towns, and the towns traded grain, wool and timber with the cities of the coast. {n}"
)


def _corpus(folder: Path) -> Path:
    """Unique documents plus every case a filter handles: exact and near duplicates, short, non-English, long."""
    docs: list[dict[str, Any]] = []
    rng = random.Random(7)
    for n in range(24):  # letters only: the shingles skip digits
        words = " ".join("".join(rng.choices(string.ascii_lowercase, k=7)) for _ in range(40 + n))
        docs.append({"id": f"d{n}", "source": "wiki" if n % 2 else "news", "content": ENGLISH.format(n=words)})
    docs.append({"id": "exact", "content": docs[3]["content"].upper()})  # same text but for case
    near = docs[5]["content"] + " Also more."
    docs.append({"id": "near", "content": near})
    docs.append({"id": "short", "content": "Too short."})
    docs.append({"id": "empty", "content": "   "})
    docs.append({"id": "greek", "content": "Το ποτάμι κυλούσε ήσυχα μέσα από την κοιλάδα και τα χωριά. " * 5})
    docs.append({"id": "long", "content": ENGLISH.format(n="tail " * 3000)})
    path = folder / "raw.jsonl"
    path.write_text("".join(json.dumps(d) + "\n" for d in docs), encoding="utf-8")
    return path


needs_spark = pytest.mark.skipif(not spark_ready(), reason="PySpark (the modelwright-spark plugin) or Java is missing")


def _rows(folder: Path, name: str) -> list[dict[str, Any]]:
    path = folder / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


@needs_spark
def test_the_spark_engine_keeps_the_same_documents_and_chunks_as_the_single_process_engine(tmp_path: Path) -> None:
    raw = _corpus(tmp_path)
    opts = PreprocessOptions(
        chunk_size_words=60, chunk_overlap_words=10, validation_split=0.2, test_split=0.1, max_doc_length=4000
    )
    single = preprocess(str(raw), tmp_path / "single", opts)
    spark = ps.preprocess_spark(str(raw), tmp_path / "spark", opts, ps.SparkOptions(cores=2))

    assert spark["engine"] == "pyspark" and spark["spark_master"] == "local[2]"
    expected = dict(single["stats"])
    assert spark["stats"] == expected
    assert expected["exact_duplicates"] == 1 and expected["near_duplicates"] == 1
    assert expected["too_short"] == 1 and expected["empty"] == 1 and expected["wrong_language"] == 1
    assert expected["truncated"] == 1

    def chunks(folder: str) -> dict[str, list[str]]:
        return {
            name: [r["id"] for r in _rows(tmp_path / folder, f"{name}.jsonl")]
            for name in ("train", "validation", "test")
        }

    one, other = chunks("single"), chunks("spark")
    everything = sorted(c for ids in one.values() for c in ids)
    assert sorted(c for ids in other.values() for c in ids) == everything  # same chunks; the held-out pick differs
    assert {k: len(v) for k, v in other.items()} != {} and len(other["validation"]) > 0 and len(other["test"]) > 0
    held = {c.rsplit("-", 1)[0] for c in other["validation"] + other["test"]}
    assert not held & {c.rsplit("-", 1)[0] for c in other["train"]}  # a document's chunks stay in one split
    first = _rows(tmp_path / "spark", "train.jsonl")[0]
    assert {"keywords", "entities", "doc_id", "chunk"} <= set(first)
    stats = json.loads((tmp_path / "spark" / "stats.json").read_text(encoding="utf-8"))
    assert stats["engine"] == "pyspark" and stats["stats"] == spark["stats"]


@needs_spark
def test_a_stop_request_cancels_the_running_spark_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ps, "MONITOR_SECONDS", 0.2)
    session = ps.spark_session(ps.SparkOptions(cores=2), "stop-test")
    try:

        def report(progress: float, message: str) -> None:
            if threading.current_thread().name == "spark-progress":
                raise StepStopped("Step stopped by the user")

        monitor = ps._Monitor(session.sparkContext, report)
        monitor.start()
        started = time.monotonic()
        with pytest.raises(StepStopped):
            try:
                session.sparkContext.parallelize(range(2), 2).map(lambda x: time.sleep(60) or x).collect()
            except Exception as exc:  # the cancelled job's error; the stop request is what surfaces
                monitor.raise_stop(exc)
                raise
        assert time.monotonic() - started < 30
        monitor.stopping.set()
        monitor.join()
    finally:
        session.stop()


def test_a_stop_request_also_cancels_a_job_that_starts_after_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ps, "MONITOR_SECONDS", 0.01)
    cancelled = threading.Semaphore(0)

    class Context:
        """Spark with no job yet when the stop request comes."""

        def statusTracker(self) -> Any:
            return type("Tracker", (), {"getActiveStageIds": lambda self: []})()

        def cancelAllJobs(self) -> None:
            cancelled.release()

    def report(progress: float, message: str) -> None:
        raise StepStopped("Step stopped by the user")

    monitor = ps._Monitor(Context(), report)
    monitor.start()
    assert all(cancelled.acquire(timeout=10) for _ in range(3))
    monitor.stopping.set()
    monitor.join(timeout=10)
    assert not monitor.is_alive()
    with pytest.raises(StepStopped):
        monitor.raise_stop(RuntimeError("cancelled"))


def test_a_missing_pyspark_is_reported_with_what_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "pyspark", None)
    with pytest.raises(ps.SparkUnavailableError, match="modelwright-spark plugin"):
        ps.check_available()


def test_missing_java_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pyspark")
    monkeypatch.delenv("JAVA_HOME", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(ps.SparkUnavailableError, match="Java 17"):
        ps.check_available()


def test_the_master_is_local_with_the_cores_unless_a_cluster_is_set() -> None:
    assert ps.SparkOptions().master_url() == "local[*]"
    assert ps.SparkOptions(cores=3).master_url() == "local[3]"
    assert ps.SparkOptions(master="spark://head:7077", cores=3).master_url() == "spark://head:7077"


def test_near_duplicates_are_found_inside_a_bucket_against_any_earlier_document() -> None:
    a = ps.shingles("one two three four five six seven eight nine ten")
    b = ps.shingles("one two three four five six seven eight nine ten eleven")
    c = ps.shingles("completely different words make up this other sentence here")
    assert list(ps.later_duplicates([(2, b), (0, a), (1, c)], 0.8)) == [2]
    assert ps.band_keys(a, ps._seeds()) == ps.band_keys(a, ps._seeds())  # the same in every worker


@needs_spark
def test_a_pyspark_step_runs_in_the_spark_environment() -> None:
    from backend.controllers.pipeline_controller import PipelineController

    with registered("modelwright-spark"):
        assert environments.environment_of("preprocessing", {"engine": "pyspark"}) == "spark"
        assert environments.environment_of("preprocessing", {"engine": "pandas"}) == "base"
        assert environments.environment_of("preprocessing", {}) == "base"
        meta = PipelineController._compute_of({"id": "p", "config": {"engine": "pyspark"}}, "preprocessing")
        assert meta == {"compute": {"compute_environment": "spark"}}


@needs_spark
def test_the_catalog_offers_both_engines_and_spark_settings_only_for_pyspark() -> None:
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    with registered("modelwright-spark"):
        stage = next(s for s in stage_catalog() if s["id"] == "preprocessing")
    engine = next(f for f in stage["fields"] if f["key"] == "engine")
    assert [o["value"] for o in engine["options"]] == ["pandas", "pyspark"] and engine["default"] == "pandas"
    assert not any(o.get("disabled") for o in engine["options"])
    spark_fields = [f for f in stage["advancedFields"] if f["key"].startswith("spark_")]
    assert {f["key"] for f in spark_fields} == {"spark_cores", "spark_memory_gb"}
    assert all(f["showWhen"] == {"engine": ["pyspark"]} for f in spark_fields)


def test_without_the_plugin_there_is_no_pyspark_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    monkeypatch.setattr(processing_engines, "ENGINES", {})  # whatever plugins this process loaded
    monkeypatch.setattr(environments, "ENVIRONMENT_RULES", [r for r in environments.ENVIRONMENT_RULES if r.value != "pyspark"])
    for stage in (s for s in stage_catalog() if s["id"] in ("preprocessing", "featurize")):
        keys = {f["key"] for f in [*stage["fields"], *stage["advancedFields"]]}
        assert not keys & {"engine", "spark_cores", "spark_memory_gb"}, stage["id"]
    with pytest.raises(processing_engines.EngineUnavailableError, match="modelwright-spark"):
        processing_engines.text_preprocessor("pyspark")
    assert environments.environment_of("preprocessing", {"engine": "pyspark"}) == "base"


def test_spark_settings_entries_must_be_spark_keys() -> None:
    from pydantic import ValidationError

    from backend.core.platform.config import Settings

    assert Settings(SPARK_CONF=["spark.executor.memory=2g"]).SPARK_CONF == ["spark.executor.memory=2g"]
    with pytest.raises(ValidationError, match=r"spark\.key=value"):
        Settings(SPARK_CONF=["executor.memory=2g"])


@needs_spark
@pytest.mark.asyncio
async def test_the_handler_runs_the_engine_the_step_chose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from modelwright_spark import plugin

    from backend.common.job_models import PreprocessingJob
    from backend.core.engines.ml.modalities.text.preprocessing_config import PreprocessingConfig
    from backend.core.features.stages import preprocessing as stage
    from backend.core.platform.config import settings

    used: dict[str, Any] = {}

    def fake_spark(
        input_path: str, out: Path, opts: PreprocessOptions, spark: ps.SparkOptions, report: Any = None
    ) -> dict[str, Any]:
        used["spark"] = spark
        stats = {"kept_documents": 1, "input_documents": 1, "train_chunks": 1, "validation_chunks": 0}
        return {"output_path": str(out), "stats": stats, "engine": "pyspark"}

    monkeypatch.setattr(plugin, "preprocess_spark", fake_spark)
    monkeypatch.setattr(settings, "SPARK_MASTER_URL", "spark://head:7077")
    monkeypatch.setattr(settings, "SPARK_CONF", ["spark.executor.memory = 2g"])
    config = PreprocessingConfig(
        input_path=str(tmp_path / "raw.jsonl"),
        output_path=str(tmp_path / "out"),
        engine="pyspark",
        spark_cores=3,
        spark_memory_gb=1.5,
    )
    job = PreprocessingJob(config=config)
    with registered("modelwright-spark"):
        result = await stage.PreprocessingHandler().execute(job)
    assert result["engine"] == "pyspark" and result["success"]
    assert used["spark"] == ps.SparkOptions(
        master="spark://head:7077", cores=3, memory_gb=1.5, conf={"spark.executor.memory": "2g"}
    )


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def spark_cluster(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """A standalone Spark cluster (one master, one worker) from PySpark's own scripts, stopped afterwards."""
    if not spark_ready():
        pytest.skip("PySpark (the modelwright-spark plugin) or Java is missing")
    import os
    import subprocess

    import pyspark

    home = Path(pyspark.__file__).parent
    logs = tmp_path_factory.mktemp("spark-cluster")
    env = {**os.environ, "SPARK_HOME": str(home)}
    port = _free_port()
    url = f"spark://127.0.0.1:{port}"
    spark_class = str(home / "bin" / "spark-class")
    master_log, worker_log = logs / "master.log", logs / "worker.log"
    with master_log.open("w") as out:
        master = subprocess.Popen(
            [
                spark_class,
                "org.apache.spark.deploy.master.Master",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--webui-port",
                str(_free_port()),
            ],
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
        )
    with worker_log.open("w") as out:
        worker = subprocess.Popen(
            [
                spark_class,
                "org.apache.spark.deploy.worker.Worker",
                url,
                "--cores",
                "2",
                "--memory",
                "1g",
                "--webui-port",
                str(_free_port()),
            ],
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
        )
    try:
        deadline = time.monotonic() + 90
        while "Successfully registered with master" not in worker_log.read_text(errors="replace"):
            if time.monotonic() > deadline or master.poll() is not None or worker.poll() is not None:
                pytest.skip(f"The standalone Spark cluster did not start; see {logs}")
            time.sleep(0.5)
        yield url
    finally:
        for process in (worker, master):
            process.terminate()
        for process in (worker, master):
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()


def test_a_configured_spark_cluster_runs_the_jobs_with_the_same_result(spark_cluster: str, tmp_path: Path) -> None:
    raw = _corpus(tmp_path)
    opts = PreprocessOptions(chunk_size_words=60, chunk_overlap_words=10, validation_split=0.2)
    single = preprocess(str(raw), tmp_path / "single", opts)
    cluster = ps.preprocess_spark(
        str(raw),
        tmp_path / "cluster",
        opts,
        ps.SparkOptions(master=spark_cluster, conf={"spark.executor.memory": "512m"}),
    )
    assert cluster["spark_master"] == spark_cluster
    assert cluster["stats"] == single["stats"]
