"""The repeat step (D29 §11): a group of steps that runs in rounds.

The graph stays loop-free. The first round is the group's own steps; each later round is added to the run as new
steps (``train-r2``), so the executor runs, records, pauses and stops them as it does every step. Steps outside the
group wait for the whole round, and read the outputs of the last round, or of the best one.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from backend.common.enums import NodeStatus
from backend.core.engines.runs.models import Pipeline, PipelineEdge, PipelineNode, Repeat
from backend.core.pipeline.engine import gates
from backend.core.pipeline.engine.artifact_resolver import retarget_inputs, set_input

logger = logging.getLogger(__name__)

REPEAT_KEY = "repeat"  # node.metadata key: {"id", "name", "round", "outcome"?, "chosen"?}
MET, UNMET, NO_IMPROVEMENT = "met", "unmet", "no_improvement"
_FINISHED = (NodeStatus.COMPLETED, NodeStatus.SKIPPED)


class RepeatError(ValueError):
    """The pipeline's repeat groups cannot run as written."""


def validate(pipeline: Pipeline) -> None:
    """Raise ``RepeatError`` unless every group names steps of the pipeline and the graph stays loop-free."""
    owner: dict[str, str] = {}
    seen: set[str] = set()
    for repeat in pipeline.repeats:
        if repeat.id in seen or repeat.id in pipeline.nodes:
            raise RepeatError(f"Two things are called {repeat.id!r}")
        seen.add(repeat.id)
        for step in repeat.steps:
            if step not in pipeline.nodes:
                raise RepeatError(f"{repeat.name}: {step!r} is not a step of the pipeline")
            if step in owner:  # also a repeat inside a repeat
                raise RepeatError(f"{repeat.name}: step {pipeline.nodes[step].name!r} is already in another repeat")
            owner[step] = repeat.id
        members = _references(pipeline, repeat)
        read = [repeat.until, *([repeat.best.value] if repeat.best else [])]
        for expression in read:
            try:
                step = gates.references(expression)
            except gates.GateError as exc:
                raise RepeatError(f"{repeat.name}: {exc}") from exc
            if step not in members:
                raise RepeatError(f"{repeat.name}: {expression!r} must read a step of the group")
        for carry in repeat.carry:
            for step in (carry.source, carry.target):
                if step not in repeat.steps:
                    raise RepeatError(f"{repeat.name}: {step!r} is carried between rounds but is not in the group")
    _check_acyclic(pipeline, owner)


def _check_acyclic(pipeline: Pipeline, owner: Mapping[str, str]) -> None:
    """A group is one step to the rest of the pipeline: a step outside it cannot sit between two of its steps."""
    waiting: dict[str, set[str]] = {owner.get(node, node): set() for node in pipeline.nodes}
    for edge in pipeline.edges:
        source, target = owner.get(edge.source, edge.source), owner.get(edge.target, edge.target)
        if source != target and target in waiting:
            waiting[target].add(source)
    while waiting:
        ready = {node for node, deps in waiting.items() if not deps & waiting.keys()}
        if not ready:
            raise RepeatError(
                "A repeat group must be one step to the pipeline: a step outside it is both before "
                "and after it, so add that step to the group or remove a connection"
            )
        for node in ready:
            del waiting[node]


def _references(pipeline: Pipeline, repeat: Repeat) -> dict[str, str]:
    """What conditions may call the group's steps (id or name), to the step's id."""
    return {**{pipeline.nodes[step].name: step for step in repeat.steps}, **{step: step for step in repeat.steps}}


@dataclass
class _Group:
    repeat: Repeat
    names: dict[str, str]  # id or name a condition uses → the step's id in round 1
    templates: dict[str, PipelineNode]  # round 1 as submitted, before any step filled its inputs in
    inside: list[PipelineEdge]
    entering: list[PipelineEdge]
    leaving: list[PipelineEdge]
    sinks: list[str]
    rounds: list[dict[str, str]] = field(default_factory=list)  # step id → its id in that round
    values: list[float | None] = field(default_factory=list)
    done: bool = False


@dataclass(frozen=True)
class Failure:
    node_id: str
    error: str


class Repeats:
    """The rounds of one run's repeat groups. ``advance`` is called whenever steps have finished."""

    def __init__(self, pipeline: Pipeline) -> None:
        validate(pipeline)
        self.pipeline = pipeline
        self._groups = [self._start(repeat) for repeat in pipeline.repeats]

    def members(self, repeat_id: str) -> list[str]:
        """The steps of every round so far of the group ``repeat_id``, or none when there is no such group."""
        return [
            node
            for group in self._groups
            if group.repeat.id == repeat_id
            for ids in group.rounds
            for node in ids.values()
        ]

    def _start(self, repeat: Repeat) -> _Group:
        pipeline, members = self.pipeline, set(repeat.steps)
        inside = [e for e in pipeline.edges if e.source in members and e.target in members]
        entering = [e for e in pipeline.edges if e.source not in members and e.target in members]
        leaving = [e for e in pipeline.edges if e.source in members and e.target not in members]
        group = _Group(
            repeat=repeat,
            names=_references(pipeline, repeat),
            templates={step: _copy(pipeline.nodes[step]) for step in repeat.steps},
            inside=inside,
            entering=entering,
            leaving=leaving,
            sinks=[s for s in repeat.steps if not any(e.source == s for e in inside)],
            rounds=[{step: step for step in repeat.steps}],
        )
        for step in repeat.steps:
            pipeline.nodes[step].metadata[REPEAT_KEY] = {"id": repeat.id, "name": repeat.name, "round": 1}
        # Whoever reads one step of the group waits for the whole round.
        consumers = dict.fromkeys(e.target for e in leaving)
        have = {(e.source, e.target) for e in pipeline.edges}
        pipeline.edges = [
            *pipeline.edges,
            *(
                PipelineEdge(source=sink, target=consumer)
                for consumer in consumers
                for sink in group.sinks
                if (sink, consumer) not in have
            ),
        ]
        return group

    def waiting(self) -> set[str]:
        """The steps after a group whose rounds are not over: nothing may be decided about them yet."""
        return {e.target for group in self._groups if not group.done for e in group.leaving}

    def advance(
        self, completed: Collection[str], skipped: Collection[str], results: Mapping[str, Any]
    ) -> list[Failure]:
        """Judge each round that has finished: add the next one, or give the group's outputs to what follows it.

        Returns the steps that must now count as failed (a condition that was never met, when the group says so)."""
        failures: list[Failure] = []
        for group in self._groups:
            if group.done:
                continue
            current = group.rounds[-1]
            if not all(node in completed or node in skipped for node in current.values()):
                continue
            if any(self.pipeline.nodes[node].status not in _FINISHED for node in current.values()):
                continue
            failure = self._judge(group, results)
            if failure:
                failures.append(failure)
        return failures

    def _judge(self, group: _Group, results: Mapping[str, Any]) -> Failure | None:
        repeat, current = group.repeat, group.rounds[-1]
        of_round: dict[str, dict[str, Any]] = {}
        for name, step in group.names.items():
            result = results.get(current[step])
            of_round[name] = result if isinstance(result, dict) else {}
        holds, why = gates.evaluate(repeat.until, of_round)
        group.values.append(_number(gates.read(repeat.best.value, of_round)) if repeat.best else None)
        number = len(group.rounds)
        logger.info("%s round %d of %d: %s", repeat.name, number, repeat.max_rounds, why)
        if holds:
            outcome = MET
        elif number >= repeat.max_rounds:
            outcome = UNMET
        elif _stale(group):
            outcome = NO_IMPROVEMENT
        else:
            self._add_round(group)
            return None
        return self._finish(group, outcome, why)

    def _add_round(self, group: _Group) -> None:
        repeat, previous, number = group.repeat, group.rounds[-1], len(group.rounds) + 1
        ids = {step: f"{step}-r{number}" for step in repeat.steps}
        taken = [new for new in ids.values() if new in self.pipeline.nodes]
        if taken:
            raise RepeatError(f"{repeat.name}: the pipeline already has a step called {taken[0]!r}")
        renames = {name: ids[step] for name, step in group.names.items()}
        added: dict[str, PipelineNode] = {}
        for step, template in group.templates.items():
            node = _copy(template)
            node.id, node.name = ids[step], f"{template.name} (round {number})"
            node.metadata[REPEAT_KEY] = {"id": repeat.id, "name": repeat.name, "round": number}
            if node.metadata.get("run_if"):  # a condition on a step of the group reads this round's
                node.metadata["run_if"] = gates.renamed(str(node.metadata["run_if"]), renames)
            if node.job is not None:
                retarget_inputs(node.job, ids)
            added[node.id] = node
        edges = [PipelineEdge(source=ids[e.source], target=ids[e.target], condition=e.condition) for e in group.inside]
        edges += [PipelineEdge(source=e.source, target=ids[e.target], condition=e.condition) for e in group.entering]
        for carry in repeat.carry:
            target = added[ids[carry.target]]
            if target.job is not None:
                set_input(target.job, carry.kind, f"@stage:{previous[carry.source]}:{carry.kind}", carry.field)
            edges.append(PipelineEdge(source=previous[carry.source], target=target.id))
        group.rounds.append(ids)
        # New objects rather than changes in place: a record of the run may be reading the old ones.
        self.pipeline.nodes = {**self.pipeline.nodes, **added}
        self.pipeline.edges = [*self.pipeline.edges, *edges]
        self._feed(group, ids)

    def _finish(self, group: _Group, outcome: str, why: str) -> Failure | None:
        repeat, last = group.repeat, group.rounds[-1]
        group.done = True
        chosen = len(group.rounds)
        scored = [(value, number) for number, value in enumerate(group.values, 1) if value is not None]
        if repeat.best and scored:
            pick = max if repeat.best.mode == "max" else min
            chosen = pick(scored, key=lambda pair: pair[0])[1]
        for number, ids in enumerate(group.rounds, 1):
            for node in ids.values():
                self.pipeline.nodes[node].metadata[REPEAT_KEY].update(outcome=outcome, chosen=number == chosen)
        self._feed(group, group.rounds[chosen - 1])
        logger.info(
            "%s ended after %d rounds (%s); the outputs are round %d's", repeat.name, len(group.rounds), outcome, chosen
        )
        if outcome == MET or not repeat.fail_when_unmet:
            return None
        node = last[group.names[gates.references(repeat.until)]]
        ran_out = "ran out of rounds" if outcome == UNMET else "stopped improving"
        return Failure(
            node, f"{repeat.name} {ran_out} after {len(group.rounds)} rounds without meeting {repeat.until} ({why})"
        )

    def _feed(self, group: _Group, ids: Mapping[str, str]) -> None:
        """Make the steps after the group wait for, and read from, the round ``ids`` describes."""
        consumers = dict.fromkeys(e.target for e in group.leaving)
        if not consumers:
            return
        every = {node for round_ids in group.rounds for node in round_ids.values()}
        edges = [e for e in self.pipeline.edges if not (e.source in every and e.target in consumers)]
        edges += [PipelineEdge(source=ids[e.source], target=e.target, condition=e.condition) for e in group.leaving]
        have = {(e.source, e.target) for e in edges}
        edges += [
            PipelineEdge(source=ids[sink], target=consumer)
            for consumer in consumers
            for sink in group.sinks
            if (ids[sink], consumer) not in have
        ]
        self.pipeline.edges = edges
        # References and conditions that name a step of the group, by any round's id or its own name.
        renames = {name: ids[step] for name, step in group.names.items()}
        renames.update({round_ids[step]: ids[step] for round_ids in group.rounds for step in ids})
        for consumer in consumers:
            node = self.pipeline.nodes[consumer]
            if node.metadata.get("run_if"):
                node.metadata["run_if"] = gates.renamed(str(node.metadata["run_if"]), renames)
            if node.job is not None:
                retarget_inputs(node.job, renames)


def _copy(node: PipelineNode) -> PipelineNode:
    """A step as it can run again: its own id and job, no status, outputs or records of an earlier run."""
    job = node.job.model_copy(deep=True, update={"job_id": uuid4()}) if node.job is not None else None
    metadata = {k: v for k, v in node.metadata.items() if k in ("run_if", "compute")}
    return PipelineNode(
        id=node.id, name=node.name, type=node.type, config=node.config.model_copy(deep=True), metadata=metadata, job=job
    )


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and value == value else None


def _stale(group: _Group) -> bool:
    """Whether the last ``patience`` rounds brought no better value than the ones before them."""
    best = group.repeat.best
    if best is None or best.patience is None or len(group.values) <= best.patience:
        return False
    sign = 1 if best.mode == "max" else -1
    earlier = [sign * v for v in group.values[: -best.patience] if v is not None]
    recent = [sign * v for v in group.values[-best.patience :] if v is not None]
    return bool(earlier) and (not recent or max(recent) <= max(earlier))
