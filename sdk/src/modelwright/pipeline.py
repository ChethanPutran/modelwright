"""``Pipeline``: steps and the order between them, as the REST API's pipeline document and run request."""

from __future__ import annotations

from typing import Any

COLUMN_WIDTH = 170  # canvas layout of a saved pipeline, in pixels
ROW_HEIGHT = 150
MARGIN = 16


class Pipeline:
    """A named pipeline. Add steps (stage ids come from ``GET /pipelines/stages``); a step runs after its ``depends_on``."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._steps: list[dict[str, Any]] = []
        self._repeats: list[dict[str, Any]] = []

    def add_step(
        self,
        step_id: str,
        stage: str,
        *,
        name: str | None = None,
        settings: dict[str, Any] | None = None,
        depends_on: list[str] | None = None,
    ) -> Pipeline:
        """Add a step; returns the pipeline so calls chain."""
        if any(s["id"] == step_id for s in self._steps):
            raise ValueError(f"Step id {step_id!r} is already used")
        self._steps.append(
            {
                "id": step_id,
                "type": stage,
                "name": name or step_id,
                "settings": dict(settings or {}),
                "depends_on": list(depends_on or []),
            }
        )
        return self

    def add_repeat(
        self,
        id: str,
        steps: list[str],
        until: str,
        max_rounds: int,
        *,
        name: str = "Repeat",
        carry: list[dict[str, Any]] | None = None,
        best: dict[str, Any] | None = None,
        fail_when_unmet: bool = False,
    ) -> Pipeline:
        """Run ``steps`` in rounds until the condition ``until`` holds, at most ``max_rounds`` times.

        ``carry`` takes outputs of one round into the next (``{"source", "kind", "target"}``); ``best``
        (``{"value", "mode", "patience"}``) gives the outputs of the best round and can stop early."""
        self._repeats.append(
            {"id": id, "name": name, "steps": list(steps), "until": until, "max_rounds": max_rounds,
             "carry": list(carry or []), "best": best, "fail_when_unmet": fail_when_unmet}
        )
        return self

    def document(self) -> dict[str, Any]:
        """The saved-pipeline document (``POST /pipelines/definitions``)."""
        ids = {s["id"] for s in self._steps}
        edges = []
        for step in self._steps:
            for source in step["depends_on"]:
                if source not in ids:
                    raise ValueError(f"Step {step['id']!r} depends on unknown step {source!r}")
                edges.append({"source": source, "target": step["id"]})
        levels: dict[str, int] = {}
        for step in self._steps:  # steps may only depend on earlier ones, so one pass finds each depth
            levels[step["id"]] = 1 + max((levels[d] for d in step["depends_on"] if d in levels), default=-1)
        rows: dict[int, int] = {}
        nodes = []
        for step in self._steps:
            level = levels[step["id"]]
            row = rows[level] = rows.get(level, -1) + 1
            nodes.append(
                {
                    **{k: v for k, v in step.items() if k != "depends_on"},
                    "position": {"x": COLUMN_WIDTH * level + MARGIN, "y": ROW_HEIGHT * row + MARGIN},
                }
            )
        return {"nodes": nodes, "edges": edges, **({"repeats": self._repeats} if self._repeats else {})}

    def run_request(self) -> dict[str, Any]:
        """The body of ``POST /pipelines/execute`` for this pipeline."""
        doc = self.document()
        return {
            "config": {
                "pipeline_json": {
                    "name": self.name,
                    "nodes": [
                        {"id": n["id"], "type": n["type"], "name": n["name"], "config": n["settings"]}
                        for n in doc["nodes"]
                    ],
                    "edges": doc["edges"],
                    **({"repeats": doc["repeats"]} if "repeats" in doc else {}),
                }
            }
        }
