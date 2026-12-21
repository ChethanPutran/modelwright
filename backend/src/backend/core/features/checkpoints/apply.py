"""Applying a retention policy to one training step's output folder (called by the training handler).

The checkpoints on disk and their metrics come from ``run_insights.scan_checkpoints`` (the same view the Checkpoints
screen lists), so the screen and the pruning agree on ids, steps and metric values.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from backend.core.engines.ml.training.retention import RetentionPolicy, prune
from backend.core.pipeline.engine.metric_series import METRIC_SERIES_KEY
from backend.core.pipeline.engine.run_insights import GRAPH_CHECKPOINT_FILE, scan_checkpoints

logger = logging.getLogger(__name__)


def apply_retention(
    output_dir: Path, metric_series: list[dict[str, Any]], policy: RetentionPolicy, keep_newest: bool
) -> list[dict[str, Any]]:
    """Prune the step's checkpoints the policy does not keep; ``keep_newest`` while the step is still training."""
    step = {"outputs": {"output_path": str(output_dir)}, METRIC_SERIES_KEY: list(metric_series)}
    # A graph's rolling checkpoint.pt is the trainer's resume point, not a ranked checkpoint: the trainer removes it.
    resume_point = output_dir / GRAPH_CHECKPOINT_FILE
    ranked = [c for c in scan_checkpoints(step) if Path(str(c.get("uri") or "")) != resume_point]
    return prune(output_dir, ranked, policy, keep_newest)


def apply_retention_logged(
    output_dir: Path, metric_series: list[dict[str, Any]], policy: RetentionPolicy, keep_newest: bool
) -> None:
    """``apply_retention`` for a training handler: a failure is logged and never fails the step."""
    try:
        apply_retention(output_dir, metric_series, policy, keep_newest)
    except OSError:
        logger.exception("Checkpoint retention failed in %s", output_dir)
