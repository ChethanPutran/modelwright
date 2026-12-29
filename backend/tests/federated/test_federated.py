"""Federated learning: the torch simulator (FedAvg, FedProx, sampling, clipping and noise), the persisted job runner
with pause, stop and live settings, and the optional Flower backend (faked)."""

from __future__ import annotations

import asyncio
import types
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from modelwright_federated.flower_backend import FlowerUnavailableError
from modelwright_federated.service import FederatedService
from modelwright_federated.simulator import FederatedSimulation, make_sites, noise_multiplier

from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped
from backend.core.features.federated import (
    FederatedConflictError,
    FederatedError,
    FederatedJobNotFoundError,
    FederatedStore,
)
from backend.core.features.federated.config import FederatedConfig, SiteSpec

SPECS = [SiteSpec(name=f"S{i}", local_samples=120) for i in range(3)]


def _sim(config: FederatedConfig, seed: int = 0) -> FederatedSimulation:
    return FederatedSimulation(make_sites(SPECS, seed), lambda: config, seed)


def test_fedavg_improves_global_accuracy() -> None:
    config = FederatedConfig(rounds=6, local_epochs=2)
    sim = _sim(config)
    before, _ = sim.evaluate()
    results = []
    sim.run(0, RunHooks(), results.append)
    assert [r.round for r in results] == [1, 2, 3, 4, 5, 6]
    assert results[-1].accuracy > before and results[-1].accuracy > 0.6
    assert pytest.approx(sum(c.weight for c in results[0].contributions)) == 1.0
    assert all(c.status == "included" for c in results[0].contributions)


def test_client_fraction_samples_sites_and_marks_the_rest_excluded() -> None:
    sim = _sim(FederatedConfig(rounds=1, client_fraction=0.4))
    result = sim.run_round(1, RunHooks())
    assert sorted(c.status for c in result.contributions) == ["excluded", "included", "included"]  # ceil(0.4 * 3) sites
    excluded = [c for c in result.contributions if c.status == "excluded"]
    assert all(c.samples_used == 0 and c.weight == 0 for c in excluded)


def test_fedprox_stays_closer_to_the_global_model_than_fedavg() -> None:
    norms = {}
    for aggregation in ("fedavg", "fedprox"):
        sim = _sim(FederatedConfig(aggregation=aggregation, proximal_mu=5.0, local_epochs=5))
        norms[aggregation] = sum(c.update_norm for c in sim.run_round(1, RunHooks()).contributions)
    assert norms["fedprox"] < norms["fedavg"]


def test_differential_privacy_clips_updates_and_reports_budget() -> None:
    config = FederatedConfig(
        rounds=4, differential_privacy={"enabled": True, "epsilon": 1000.0, "delta": 1e-5, "clip_norm": 0.05}
    )
    sim = _sim(config)
    before = sim.state()
    result = sim.run_round(1, RunHooks())
    after = sim.state()
    moved = sum(float(((after[k] - before[k]) ** 2).sum()) for k in before) ** 0.5
    assert moved <= 0.05 + 0.1  # clipped (the noise at epsilon 1000 is tiny)
    assert result.epsilon_spent == pytest.approx(1000.0 * (1 / 4) ** 0.5)
    assert noise_multiplier(config) > 0


def test_stop_raises_between_sites() -> None:
    sim = _sim(FederatedConfig(rounds=3))
    with pytest.raises(TrainingStopped):
        sim.run(0, RunHooks(control=lambda: "stopped"), lambda r: None)


@pytest_asyncio.fixture
async def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FederatedService]:
    from backend.core.platform.config import settings

    monkeypatch.setattr(settings, "MODEL_STORAGE_PATH", tmp_path / "models")
    store = FederatedStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    svc = FederatedService(store)
    yield svc
    await svc.shutdown()
    await store.close()


REQUEST: dict[str, Any] = {
    "name": "t",
    "site_count": 3,
    "seed": 1,
    "settings": {"rounds": 3, "local_epochs": 1},
}


@pytest.mark.asyncio
async def test_job_runs_to_completion_and_persists_rounds_and_contributions(service: FederatedService) -> None:
    job = await service.create("default", REQUEST, "tester")
    assert job["status"] == "pending"
    await service.wait(job["id"])
    done = await service.get("default", job["id"])
    assert done["status"] == "completed" and done["round"] == 3 and done["error"] is None
    assert Path(done["model_path"]).is_file()
    assert all(s["last_round"] == 3 for s in done["sites"])
    rounds = await service.rounds("default", job["id"])
    assert [r["round"] for r in rounds] == [1, 2, 3] and rounds[-1]["global_accuracy"] is not None
    contributions = await service.contributions("default", job["id"], 2)
    assert {c["site_name"] for c in contributions} == {"Site 1", "Site 2", "Site 3"}


@pytest.mark.asyncio
async def test_jobs_are_scoped_to_their_project(service: FederatedService) -> None:
    job = await service.create("p_a", REQUEST, None)
    await service.wait(job["id"])
    assert await service.list_jobs("p_b") == []
    with pytest.raises(FederatedJobNotFoundError):
        await service.get("p_b", job["id"])


@pytest.mark.asyncio
async def test_pause_holds_the_job_and_stop_ends_it(service: FederatedService) -> None:
    request = {**REQUEST, "settings": {"rounds": 500, "local_epochs": 1}}
    job = await service.create("default", request, None)
    for _ in range(200):  # wait for the first round
        if (await service.get("default", job["id"]))["round"] >= 1:
            break
        await asyncio.sleep(0.05)
    paused = await service.control("default", job["id"], "pause")
    assert paused["status"] == "paused"
    await asyncio.sleep(0.4)  # in-flight round may finish; then it holds
    held = (await service.get("default", job["id"]))["round"]
    await asyncio.sleep(0.4)
    assert (await service.get("default", job["id"]))["round"] == held
    assert (await service.control("default", job["id"], "resume"))["status"] == "running"
    await service.control("default", job["id"], "stop")
    await service.wait(job["id"])
    assert (await service.get("default", job["id"]))["status"] == "stopped"
    with pytest.raises(FederatedConflictError):
        await service.control("default", job["id"], "pause")


@pytest.mark.asyncio
async def test_settings_change_applies_to_later_rounds(service: FederatedService) -> None:
    job = await service.create("default", {**REQUEST, "settings": {"rounds": 400}}, None)
    for _ in range(200):
        if (await service.get("default", job["id"]))["round"] >= 1:
            break
        await asyncio.sleep(0.05)
    current = (await service.get("default", job["id"]))["settings"]
    # Relative to the rounds already finished: a fixed small number races a fast runner (rounds cannot go below those).
    target = (await service.get("default", job["id"]))["round"] + 6
    changed = await service.update_settings(
        "default", job["id"], {**current, "rounds": target, "aggregation": "fedprox"}
    )
    assert changed["settings"]["rounds"] == target and changed["settings"]["aggregation"] == "fedprox"
    await service.wait(job["id"])
    assert (await service.get("default", job["id"]))["round"] <= target
    with pytest.raises(FederatedConflictError):
        await service.update_settings("default", job["id"], current)  # finished


@pytest.mark.asyncio
async def test_invalid_requests_are_refused(service: FederatedService) -> None:
    with pytest.raises(FederatedError):
        await service.create("default", {"name": "x", "site_count": 1}, None)
    with pytest.raises(FlowerUnavailableError):
        await service.create("default", {**REQUEST, "backend": "flower"}, None)  # flwr is not installed in tests
    job = await service.create("default", REQUEST, None)
    with pytest.raises(FederatedError):
        await service.control("default", job["id"], "explode")
    await service.wait(job["id"])


@pytest.mark.asyncio
async def test_flower_backend_runs_through_an_injected_module(tmp_path: Path) -> None:
    """The Flower backend is imported lazily; a fake module drives the same hooks without the package."""
    calls: dict[str, Any] = {}

    class NumPyClient:
        def to_client(self) -> NumPyClient:
            return self

    def start_simulation(*, client_fn: Any, num_clients: int, config: Any, strategy: Any) -> None:
        calls["clients"], calls["strategy"] = num_clients, strategy
        client_fn("0")
        for round_number in range(1, config.num_rounds + 1):
            strategy.evaluate_fn(round_number, strategy.initial_parameters, {})

    class Strategy:
        def __init__(self, **options: Any) -> None:
            self.__dict__.update(options)

    flwr = types.SimpleNamespace(
        client=types.SimpleNamespace(NumPyClient=NumPyClient),
        common=types.SimpleNamespace(
            ndarrays_to_parameters=lambda arrays: arrays, parameters_to_ndarrays=lambda parameters: parameters
        ),
        server=types.SimpleNamespace(
            ServerConfig=lambda num_rounds: types.SimpleNamespace(num_rounds=num_rounds),
            strategy=types.SimpleNamespace(FedAvg=Strategy, FedProx=Strategy),
        ),
        simulation=types.SimpleNamespace(start_simulation=start_simulation),
    )
    store = FederatedStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    service = FederatedService(store, flower=flwr)  # type: ignore[arg-type]
    job = await service.create("default", {**REQUEST, "backend": "flower", "settings": {"rounds": 2}}, None)
    await service.wait(job["id"])
    done = await service.get("default", job["id"])
    assert done["status"] == "completed", done["error"]
    assert done["round"] == 2 and calls["clients"] == 3
    assert [r["round"] for r in await service.rounds("default", job["id"])] == [1, 2]
    await service.shutdown()
    await store.close()
