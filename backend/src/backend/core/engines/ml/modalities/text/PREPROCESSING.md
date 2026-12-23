# Preprocessing Module

This package holds `config.py`: `PreprocessingConfig`, the single source of the preprocessing stage's defaults and limits
(cleaning, deduplication threshold, output format and path). The stage catalog builds the UI fields from it.

The work itself is done by `preprocess.py` (the `pandas` engine, one process) or by an engine a plugin registers in
`ml/processing_engines.py`: `pyspark` (D23 phase 6) comes with the `modelwright-spark` plugin
(`plugins/modelwright-spark/src/modelwright_spark/preprocess.py`). The step's `engine` picks one, in the pipeline's
preprocessing handler. Both engines
use the per-document functions of `preprocess.py` (`screen`, `document`, `chunk_rows`, `held_out_counts`). (An earlier
Spark implementation was never wired into the pipeline and was removed, ISS-0008.)

Add a new option to `PreprocessingConfig` and implement it in those per-document functions, so both engines get it; the
frontend needs no change.
