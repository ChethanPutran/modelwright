"""Optional Flower (``flwr``) backend: the same sites and model, with Flower's simulation engine and strategies.

``flwr`` is imported only here and only when a job asks for it (``backend="flower"``); a missing install raises
``FlowerUnavailableError`` with the install hint. The caller can pass the module in (tests inject a fake). Flower
reports a round's global metrics but not each client's part, so rounds have no per-site contributions.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from types import ModuleType
from typing import Any

from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped
from backend.core.features.federated import FederatedError
from backend.core.features.federated.config import FederatedConfig
from modelwright_federated.simulator import (
    LEARNING_RATE,
    SiteData,
    build_model,
    epsilon_spent,
)


class FlowerUnavailableError(FederatedError):
    """``flwr`` is not installed."""


def load_flower() -> ModuleType:
    try:
        return importlib.import_module("flwr")
    except ImportError as exc:
        raise FlowerUnavailableError("The Flower backend needs the package 'flwr' in the backend's environment") from exc


def _arrays(model: Any) -> list[Any]:
    return [v.detach().cpu().numpy() for v in model.state_dict().values()]


def _load(model: Any, arrays: list[Any]) -> None:
    import torch

    model.load_state_dict({k: torch.tensor(a) for k, a in zip(model.state_dict().keys(), arrays, strict=True)})


def run_flower(
    sites: list[SiteData],
    config: FederatedConfig,
    hooks: RunHooks,
    on_round: Callable[[int, float, float, float | None], None],
    flwr: ModuleType | None = None,
) -> None:
    """Run ``config.rounds`` rounds through Flower; ``on_round(round, accuracy, loss, epsilon)`` after each."""
    import torch
    from torch import nn

    flwr = flwr or load_flower()
    reference = build_model()

    class SiteLogic:
        """The client's methods; ``flwr``'s NumPyClient base is added below because the module is only known at run time."""

        def __init__(self, site: SiteData) -> None:
            self.site = site

        def get_parameters(self, config: dict[str, Any]) -> list[Any]:
            return _arrays(reference)

        def fit(self, parameters: list[Any], fit_config: dict[str, Any]) -> tuple[list[Any], int, dict[str, Any]]:
            model = build_model()
            _load(model, parameters)
            optimiser = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
            for _ in range(config.local_epochs):
                optimiser.zero_grad()
                torch.autograd.backward(nn.functional.cross_entropy(model(self.site.train_x), self.site.train_y))
                optimiser.step()
            return _arrays(model), len(self.site.train_x), {}

        def evaluate(self, parameters: list[Any], eval_config: dict[str, Any]) -> tuple[float, int, dict[str, Any]]:
            model = build_model()
            _load(model, parameters)
            logits = model(self.site.test_x)
            loss = float(nn.functional.cross_entropy(logits, self.site.test_y))
            return (
                loss,
                len(self.site.test_x),
                {"accuracy": float((logits.argmax(1) == self.site.test_y).float().mean())},
            )

    site_client = type(
        "SiteClient",
        (flwr.client.NumPyClient,),
        {k: v for k, v in vars(SiteLogic).items() if not k.startswith("__") or k == "__init__"},
    )

    def evaluate_global(server_round: int, parameters: Any, _: dict[str, Any]) -> tuple[float, dict[str, float]] | None:
        if server_round == 0:
            return None
        if hooks.control() == "stopped":
            raise TrainingStopped("federated job stopped")
        model = build_model()
        _load(model, flwr.common.parameters_to_ndarrays(parameters))
        x = torch.cat([s.test_x for s in sites])
        y = torch.cat([s.test_y for s in sites])
        logits = model(x).detach()
        loss, accuracy = float(nn.functional.cross_entropy(logits, y)), float((logits.argmax(1) == y).float().mean())
        on_round(server_round, accuracy, loss, epsilon_spent(config, server_round))
        return loss, {"accuracy": accuracy}

    strategy_class = flwr.server.strategy.FedProx if config.aggregation == "fedprox" else flwr.server.strategy.FedAvg
    options: dict[str, Any] = {
        "fraction_fit": config.client_fraction,
        "min_available_clients": len(sites),
        "evaluate_fn": evaluate_global,
        "initial_parameters": flwr.common.ndarrays_to_parameters(_arrays(reference)),
    }
    if config.aggregation == "fedprox":
        options["proximal_mu"] = config.proximal_mu
    flwr.simulation.start_simulation(
        client_fn=lambda cid: site_client(sites[int(cid)]).to_client(),
        num_clients=len(sites),
        config=flwr.server.ServerConfig(num_rounds=config.rounds),
        strategy=strategy_class(**options),
    )
