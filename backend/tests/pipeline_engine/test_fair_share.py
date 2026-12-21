"""Projects in parallel (D23 phase 3): fair share between projects waiting for the same units, unit reservations,
and two projects submitting many steps at once. That neither project sees the other's runs or files is covered by
phase 0's isolation tests (tests/security/test_projects.py, ISS-0416)."""

from __future__ import annotations

import asyncio
from collections import deque

import pytest

from backend.core.pipeline.compute.nodes import ComputeUnit, Node
from backend.core.pipeline.engine.placement import (
    CPU_POOL,
    GPU_POOL,
    PlacementError,
    Placer,
    StepRequirements,
    UnitView,
    units_from_plans,
)


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def _unit(name: str, pools: list[str] | None = None, gpus: int = 0, projects: list[str] | None = None) -> UnitView:
    return UnitView(
        unit_id=f"box/{name}", node_id="box", pools=pools or [CPU_POOL], gpus=gpus, project_ids=projects or []
    )


def _req(project: str, priority: int = 2, pool: str = CPU_POOL) -> StepRequirements:
    return StepRequirements(pool=pool, project_id=project, priority=priority)


def test_the_project_with_less_recent_use_goes_first() -> None:
    clock = Clock()
    placer = Placer(fair_share_hours=24, clock=clock)
    placer.usage["a"] = deque([(clock.now, 3.0)])  # project a used 3 unit-hours today
    placer.enter("a-1", _req("a"))
    clock.now += 10
    placer.enter("b-1", _req("b"))  # b asked later but used nothing
    units = [_unit("cpu0")]
    waiting = placer.choose(_req("a"), units, task_id="a-1")
    assert waiting.wait and "steps of b go first" in waiting.reason
    assert placer.choose(_req("b"), units, task_id="b-1").unit_id == "box/cpu0"


def test_with_equal_use_priority_then_age_decide() -> None:
    clock = Clock()
    placer = Placer(fair_share_hours=24, clock=clock)
    placer.enter("a-1", _req("a", priority=2))
    clock.now += 1
    placer.enter("b-1", _req("b", priority=0))  # more urgent
    units = [_unit("cpu0")]
    assert placer.choose(_req("a", priority=2), units, task_id="a-1").wait
    assert placer.choose(_req("b", priority=0), units, task_id="b-1").unit_id == "box/cpu0"
    placer.leave("b-1")
    clock.now += 1
    placer.enter("c-1", _req("c", priority=2))  # same priority as a-1 but younger
    assert placer.choose(_req("c"), units, task_id="c-1").wait
    assert placer.choose(_req("a"), units, task_id="a-1").unit_id == "box/cpu0"


def test_a_step_ahead_only_holds_units_it_fits() -> None:
    clock = Clock()
    placer = Placer(fair_share_hours=24, clock=clock, idle_gpu_takes_cpu=False)
    placer.enter("b-gpu", _req("b", pool=GPU_POOL))  # ahead, but needs a GPU unit
    clock.now += 1
    placer.enter("a-cpu", _req("a"))
    placer.usage["a"] = deque([(clock.now, 1.0)])
    units = [_unit("cpu0"), _unit("gpu0", pools=[GPU_POOL], gpus=1)]
    assert placer.choose(_req("a"), units, task_id="a-cpu").unit_id == "box/cpu0"


def test_usage_counts_running_steps_and_leaves_the_window() -> None:
    clock = Clock()
    placer = Placer(fair_share_hours=1, clock=clock)
    placer.enter("a-1", _req("a"))
    placer.claim("box/gpu0", "a-1", unit_gpus=2)
    clock.now += 1800
    assert placer.recent_usage("a") == pytest.approx(1.0)  # half an hour on two GPUs, still running
    placer.release("box/gpu0", "a-1")
    assert placer.recent_usage("a") == pytest.approx(1.0)
    clock.now += 3601
    assert placer.recent_usage("a") == 0.0


def test_a_window_of_zero_orders_by_priority_and_age_only() -> None:
    clock = Clock()
    placer = Placer(fair_share_hours=0, clock=clock)
    placer.usage["a"] = deque([(clock.now, 50.0)])
    placer.enter("a-1", _req("a"))
    clock.now += 1
    placer.enter("b-1", _req("b"))
    units = [_unit("cpu0")]
    assert placer.choose(_req("b"), units, task_id="b-1").wait
    assert placer.choose(_req("a"), units, task_id="a-1").unit_id == "box/cpu0"


def test_reserved_units_take_only_their_projects_steps_and_are_preferred_by_them() -> None:
    placer = Placer(fair_share_hours=24)
    units = [_unit("cpu0"), _unit("cpu1", projects=["a"])]
    assert placer.choose(_req("a"), units).unit_id == "box/cpu1"
    assert placer.choose(_req("b"), units).unit_id == "box/cpu0"
    only_reserved = [_unit("cpu1", projects=["a"])]
    with pytest.raises(PlacementError, match="reserved for projects other than b"):
        placer.choose(_req("b"), only_reserved)


def test_reservations_come_from_the_plan_also_for_live_units() -> None:
    node = Node(id="box", kind="local")
    unit = ComputeUnit.make("box", "cpu0", pools=["cpu"], project_ids=[" a ", "a", ""])
    assert unit.project_ids == ["a"]
    planned = units_from_plans([(node, [unit])])
    live = [UnitView(unit_id="box/cpu0", node_id="box", pools=[CPU_POOL], gpus=0)]
    placer = Placer(fair_share_hours=24)
    with pytest.raises(PlacementError, match="reserved"):
        placer.choose(_req("b"), live, planned)
    assert placer.choose(_req("a"), live, planned).unit_id == "box/cpu0"


async def _run_project(
    placer: Placer, units: list[UnitView], project: str, steps: int, done: list[str], where: dict[str, set[str]]
) -> None:
    async def step(n: int) -> None:
        task = f"{project}-{n}"
        req = _req(project)
        placer.enter(task, req)
        try:
            while True:
                async with placer.lock:
                    decision = placer.choose(req, units, task_id=task)
                    if decision.unit_id:
                        placer.claim(decision.unit_id, task)
                if decision.unit_id:
                    break
                await asyncio.sleep(0.001)
        finally:
            placer.leave(task)
        where.setdefault(project, set()).add(decision.unit_id)
        await asyncio.sleep(0.005)
        placer.release(decision.unit_id, task)
        done.append(project)

    await asyncio.gather(*(step(n) for n in range(steps)))


def _two_projects(placer: Placer, units: list[UnitView]) -> tuple[list[str], dict[str, set[str]]]:
    done: list[str] = []
    where: dict[str, set[str]] = {}

    async def main() -> None:
        first = asyncio.create_task(_run_project(placer, units, "a", 12, done, where))
        await asyncio.sleep(0.002)  # a's twelve steps are all waiting before b submits
        await asyncio.gather(first, _run_project(placer, units, "b", 12, done, where))

    asyncio.run(main())
    assert sorted(done) == ["a"] * 12 + ["b"] * 12
    assert not placer.claims and not placer.tickets and not placer.running
    return done, where


@pytest.mark.parametrize("hours", [24.0, 0.0])
def test_two_projects_with_many_steps_both_progress(hours: float) -> None:
    done, _ = _two_projects(Placer(fair_share_hours=hours), [_unit("cpu0"), _unit("cpu1")])
    if hours:
        assert "b" in done[:6], f"b waited behind a's steps: {done}"
    else:  # without fair share the older steps go first: the order the test above guards against
        assert done[:10] == ["a"] * 10


def test_with_reserved_units_both_projects_run_and_reservations_hold() -> None:
    units = [_unit("cpu0"), _unit("cpu1"), _unit("cpu2", projects=["b"])]
    done, where = _two_projects(Placer(fair_share_hours=24), units)
    assert "b" in done[:6]
    assert "box/cpu2" not in where["a"]


def test_the_dispatcher_reads_the_project_and_priority_of_the_run() -> None:
    from uuid import uuid4

    from backend.core.pipeline.engine.orchestration.pipeline_bridge import _project_and_priority
    from backend.core.pipeline.engine.quotas import get_quota_gate

    execution = uuid4()
    gate = get_quota_gate()
    gate.register_execution(execution, "vision", 0)
    try:
        assert _project_and_priority(str(execution), 2) == ("vision", 0)
    finally:
        gate.unregister_execution(execution)
    assert _project_and_priority(uuid4(), 2) == (None, 2)
    assert _project_and_priority("not-a-run", 3) == (None, 3)
