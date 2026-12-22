"""Limits of data-pipeline previews and the config of a build job (the single source of these numbers)."""

from __future__ import annotations

DEFAULT_SAMPLE_ROWS = 200
MAX_SAMPLE_ROWS = 1000
# Samples a preview returns with pictures (the design shows a row of eight).
PREVIEW_SAMPLES_SHOWN = 8
# A preview stops with an error after this long; it runs on a sample, so this is generous.
PREVIEW_TIME_LIMIT_SECONDS = 60.0
# A preview whose generator calls a language model waits for its answers (a few requests of several seconds each).
PREVIEW_MODEL_TIME_LIMIT_SECONDS = 180.0
# The preview process is killed this long after the time limit (start-up of the process, and a step stuck in one
# call that never reaches the time-limit check; ISS-0159).
PREVIEW_KILL_GRACE_SECONDS = 15.0
# How long a cached preview (its result and files) is kept.
PREVIEW_TTL_SECONDS = 24 * 3600
# Longest side of a preview's before/after files, and the size of the inline thumbnail.
PREVIEW_FILE_MAX_SIDE = 512
THUMBNAIL_SIZE = (92, 70)
# A label whose count is below this share of the largest label's is reported as rare.
RARE_CLASS_SHARE = 0.2
# Source rows read to list the columns a step can choose from (only their names and a few values are used).
COLUMN_SAMPLE_ROWS = 100
