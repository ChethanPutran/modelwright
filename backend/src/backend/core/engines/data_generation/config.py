"""Limits and defaults of data generation (D25): the single source the API, the generator step and the screen read."""

from __future__ import annotations

MAX_ROWS_PER_RUN = 200_000  # rows one run or one generator step may generate
DEFAULT_RUN_ROWS = 1_000
DEFAULT_PREVIEW_ROWS = 20
MAX_PREVIEW_ROWS = 200
MAX_TABLE_CELLS = 20_000_000  # rows x columns of one table generated in memory (about 160 MB of float64)
MAX_SEED = 2**31 - 1
MAX_EXCLUSIONS = 10_000  # row keys a generator's exclusion list holds
