"""The text steps on a Spark DataFrame: clean texts, filter texts, remove near duplicates (plugin ``modelwright-spark``).

They call the functions the built-in steps call (``clean_text``, ``looks_like_language``) as Spark UDFs, so a text is
cleaned and judged the same way on every executor; the length filter is native. Near duplicates use the banded
MinHash of the PySpark Preprocess engine (``preprocess.later_duplicates``). Where they differ from the built-in steps:

- **Near duplicates:** a text is dropped when an earlier one (in input order) is similar enough, whether or not that
  earlier one was kept (see ``preprocess``): a chain A ~ B ~ C, with A and C not similar, keeps A and C on the built-in
  engine and only A here.
- **An empty cell** (null) counts as a row without the column: it passes through unchanged. The built-in steps read
  it as the text ``""``, which Clean text writes back and a shortest length above 0 drops.
- **A value that is not text** (a number in the text column) keeps its type when cleaning leaves it as it was
  (``native_bridge.restore``); the built-in step turns it into text.

Split into chunks adds rows, which a framework step cannot do (``native_bridge.result_rows``): it runs on the
built-in engine.
"""

from __future__ import annotations

from typing import Any

from backend.core.engines.ml.modalities.text.preprocess import PreprocessOptions, clean_text, looks_like_language
from backend.core.features.data_pipelines.native_bridge import POS
from backend.core.features.data_pipelines.rows import RunContext
from backend.core.features.data_pipelines.steps.base import NativeResult
from backend.core.features.data_pipelines.steps.text_steps import check_lengths
from modelwright_spark.ops import F, _col, _need_column, _text, _type
from modelwright_spark.preprocess import _seeds, band_keys, later_duplicates, shingles

ORDER = "__mw_text_order__"  # the input order a script's frame gets when it has none


def _clean(opts: PreprocessOptions, text: str | None) -> str | None:
    return None if text is None else clean_text(text, opts)


def _english(language: str, text: str | None) -> bool:
    return text is None or looks_like_language(text, language)


def _need_text(node_id: str, df: Any, column: str) -> None:
    _need_column(node_id, df, column.strip() and column, "Enter the text column")


def spark_clean_text(node_id: str, s: Any, df: Any, ctx: RunContext) -> NativeResult:
    _need_text(node_id, df, s.column)
    opts = PreprocessOptions(clean_method=s.method, remove_urls=s.remove_urls, lowercase=s.lowercase)
    clean = F.udf(lambda text: _clean(opts, text), "string")
    return NativeResult(df.withColumn(s.column, clean(_text(df, s.column))))


def spark_filter_text(node_id: str, s: Any, df: Any, ctx: RunContext) -> NativeResult:
    _need_text(node_id, df, s.column)
    check_lengths(node_id, s)
    text = _col(s.column) if _type(df, s.column) == "string" else _text(df, s.column)
    keep = F.length(text).between(s.min_chars, s.max_chars)
    if s.language != "any":
        language = s.language
        keep = keep & F.udf(lambda value: _english(language, value), "boolean")(text)
    return NativeResult(df.filter(text.isNull() | keep))


def drop_near_duplicates(df: Any, column: str, threshold: float, order: str | None = None) -> Any:
    """``df`` without the rows whose ``column`` text is at least ``threshold`` similar to an earlier row's, earlier
    meaning a smaller ``order`` value (None: the frame's own order, as ``monotonically_increasing_id`` gives it)."""
    numbered = df if order else df.withColumn(ORDER, F.monotonically_increasing_id())
    key = order or ORDER
    seeds = _seeds()
    texts = numbered.select(_col(key), _col(column).cast("string")).rdd.filter(lambda r: r[1] is not None)
    signed = texts.map(lambda r: (r[0], shingles(r[1])))
    buckets = signed.flatMap(lambda ps: [(band, ps) for band in band_keys(ps[1], seeds)]).groupByKey()
    dropped = buckets.flatMap(lambda kv: later_duplicates(kv[1], threshold)).distinct().map(lambda p: (p,))
    gone = df.sparkSession.createDataFrame(dropped, f"`{key}` long")
    kept = numbered.join(gone, key, "left_anti")
    return kept if order else kept.drop(ORDER)


def spark_near_duplicates(node_id: str, s: Any, df: Any, ctx: RunContext) -> NativeResult:
    _need_text(node_id, df, s.column)
    return NativeResult(drop_near_duplicates(df, s.column, s.threshold, order=POS))


# step id -> its Spark version (Split into chunks has none: it adds rows)
OPS = {
    "clean_text": spark_clean_text,
    "filter_text": spark_filter_text,
    "remove_near_duplicates": spark_near_duplicates,
}
