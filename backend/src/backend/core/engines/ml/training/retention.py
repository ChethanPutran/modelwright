"""Checkpoint retention: which checkpoints of a training step to keep, pruning the rest and recording what was pruned.

A policy keeps the ``keep_best`` checkpoints ranked by one metric and, with ``keep_last``, the newest one. A checkpoint
that never saw the metric is not ranked (it can be kept only as the newest). While a step trains, the newest checkpoint
is always kept as well: it is what a stopped run resumes from.

Pruned checkpoints are deleted from disk and listed in ``checkpoints/retention.json`` next to them (step, epoch,
metrics, size), so the Checkpoints screen can show what was freed. Plain module: no FastAPI or engine imports.
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

LEDGER_FILE = "retention.json"
CHECKPOINTS_DIR = "checkpoints"


@dataclass(frozen=True)
class RetentionPolicy:
    """A project's checkpoint retention policy."""

    keep_best: int
    metric: str
    mode: Literal["max", "min"]
    keep_last: bool

    @property
    def is_active(self) -> bool:
        """True when the policy keeps anything after a step completes."""
        return self.keep_best > 0 or self.keep_last

    def label(self) -> str:
        """The policy in words: 'best 3 by val_accuracy + last'."""
        parts = [f"best {self.keep_best} by {self.metric}"] if self.keep_best else []
        if self.keep_last:
            parts.append("last")
        return " + ".join(parts) if parts else "none kept after a completed step"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# What the trainers did before retention existed: nothing is kept once a step completes (a stopped step keeps its
# newest checkpoint so it can resume). A project without a saved policy keeps this behaviour.
DEFAULT_POLICY = RetentionPolicy(keep_best=0, metric="val_loss", mode="min", keep_last=False)


def kept_ids(checkpoints: list[dict[str, Any]], policy: RetentionPolicy, keep_newest: bool) -> set[str]:
    """Ids of the checkpoints the policy keeps. ``checkpoints`` carry ``id``, ``step`` and ``metrics``."""
    if not checkpoints:
        return set()
    keep: set[str] = set()
    newest = max(checkpoints, key=lambda c: c["step"])
    if policy.keep_last or keep_newest:
        keep.add(newest["id"])
    ranked = [c for c in checkpoints if isinstance((c.get("metrics") or {}).get(policy.metric), (int, float))]
    ranked.sort(key=lambda c: float(c["metrics"][policy.metric]), reverse=policy.mode == "max")
    keep.update(c["id"] for c in ranked[: policy.keep_best])
    return keep


def _ledger_path(output_dir: Path) -> Path:
    return output_dir / CHECKPOINTS_DIR / LEDGER_FILE


def read_ledger(output_dir: Path | None) -> list[dict[str, Any]]:
    """Checkpoints pruned from a training output so far (oldest first); empty when none were."""
    if output_dir is None:
        return []
    try:
        loaded = json.loads(_ledger_path(output_dir).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        logger.warning("Unreadable checkpoint retention ledger in %s", output_dir)
        return []
    pruned = loaded.get("pruned") if isinstance(loaded, dict) else None
    return [p for p in pruned or [] if isinstance(p, dict)]


def _write_ledger(output_dir: Path, policy: RetentionPolicy, pruned: list[dict[str, Any]]) -> None:
    path = _ledger_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"policy": policy.to_dict(), "pruned": pruned}, indent=2), encoding="utf-8")
    tmp.replace(path)


def prune(
    output_dir: Path, checkpoints: list[dict[str, Any]], policy: RetentionPolicy, keep_newest: bool
) -> list[dict[str, Any]]:
    """Delete the checkpoints the policy does not keep and record them in the ledger; returns the pruned ones.

    ``checkpoints`` are the step's checkpoints on disk (``uri`` is their folder or file)."""
    keep = kept_ids(checkpoints, policy, keep_newest)
    return delete_checkpoints(output_dir, [c for c in checkpoints if c["id"] not in keep], policy, policy.label())


def delete_checkpoints(
    output_dir: Path, doomed: list[dict[str, Any]], policy: RetentionPolicy, reason: str
) -> list[dict[str, Any]]:
    """Delete these checkpoints and record them in the step's ledger (``reason`` is logged: the policy or the quota)."""
    pruned: list[dict[str, Any]] = []
    for checkpoint in doomed:
        if not checkpoint.get("uri"):
            continue
        path = Path(str(checkpoint["uri"]))
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        except FileNotFoundError:
            continue
        except OSError:
            logger.exception("Could not prune checkpoint %s", path)
            continue
        pruned.append(
            {
                "id": checkpoint["id"],
                "step": checkpoint["step"],
                "epoch": checkpoint.get("epoch"),
                "metrics": checkpoint.get("metrics") or {},
                "size_bytes": checkpoint.get("size_bytes"),
                "created_at": checkpoint.get("created_at"),
                "pruned_at": datetime.now(UTC).isoformat(),
            }
        )
    if pruned:
        _write_ledger(output_dir, policy, [*read_ledger(output_dir), *pruned])
        logger.info("Pruned %d checkpoint(s) in %s (%s)", len(pruned), output_dir, reason)
    return pruned
