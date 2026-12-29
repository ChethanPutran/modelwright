"""Muon for the weight matrices of a model and AdamW for everything else, as one optimizer.

Muon (Jordan et al., 2024) turns the momentum of a weight matrix into a nearly orthogonal one before the step, so rare
directions move as much as frequent ones. It is defined for matrices only: embedding tables, convolution kernels, norms
and biases keep AdamW. The matrix steps are scaled to the size of AdamW's (Liu et al., 2025, "Muon is scalable for LLM
training"), so the learning rate and weight decay of an AdamW run are a good start for both.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn

MATRIX_AXES = 2


def matrices(model: nn.Module) -> set[int]:
    """The ids of the parameters Muon steps: the weight matrices that are not a lookup table. An output layer that
    shares its weights with the embedding counts as the table."""
    tables = {id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters(recurse=False)}
    return {id(p) for p in model.parameters() if p.requires_grad and p.ndim == MATRIX_AXES and id(p) not in tables}


class MuonAdamW(torch.optim.Optimizer):
    """Two optimizers behind one interface. ``param_groups`` are the very groups of the two, so a learning-rate schedule
    or a gradient scaler works on both."""

    def __init__(self, groups: list[dict[str, Any]], muon_ids: set[int], lr: float) -> None:
        super().__init__([dict(g) for g in groups], {"lr": lr})
        split: dict[bool, list[dict[str, Any]]] = {True: [], False: []}
        for group in groups:
            for is_matrix, own in split.items():
                if params := [p for p in group["params"] if (id(p) in muon_ids) is is_matrix]:
                    own.append({**group, "params": params})
        self.parts: dict[str, torch.optim.Optimizer] = {}
        if split[True]:
            self.parts["muon"] = torch.optim.Muon(split[True], lr=lr, adjust_lr_fn="match_rms_adamw")
        if split[False]:
            self.parts["adamw"] = torch.optim.AdamW(split[False], lr=lr)
        self._share_groups()

    def _share_groups(self) -> None:
        self.param_groups = [g for part in self.parts.values() for g in part.param_groups]

    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for part in self.parts.values():
            part.step()
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {name: part.state_dict() for name, part in self.parts.items()}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if set(state_dict) != set(self.parts):
            raise ValueError(
                f"The checkpoint has the optimizer state of {sorted(state_dict)}, not {sorted(self.parts)}"
            )
        for name, part in self.parts.items():
            part.load_state_dict(state_dict[name])
        self._share_groups()  # loading replaces the groups of a part
