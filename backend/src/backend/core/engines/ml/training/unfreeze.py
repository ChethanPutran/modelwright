"""Step-by-step unfreezing (Howard and Ruder, 2018): training starts with the last block and what follows it, and works
its way down, so the general layers near the input move last and least."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch.nn as nn


def stages(model: nn.Module) -> list[list[nn.Parameter]]:
    """Parameter groups in the order they start to train: the last block with everything after the blocks, then each
    block below it, then what comes before the blocks (the embeddings, and a head that shares their weights)."""
    import torch.nn as nn

    lists = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.ModuleList) and len(m)]
    if not lists:
        raise ValueError("Step-by-step unfreezing needs a model made of a list of blocks; this one has none")
    name, blocks = max(lists, key=lambda found: len(found[1]))
    groups: list[list[nn.Parameter]] = [[] for _ in blocks]
    before: list[nn.Parameter] = []
    after = groups[-1]
    seen_blocks = False
    for key, parameter in model.named_parameters():  # in the order the model registers them: input first
        if key.startswith(f"{name}."):
            seen_blocks = True
            groups[int(key[len(name) + 1 :].split(".", 1)[0])].append(parameter)
        else:
            (after if seen_blocks else before).append(parameter)
    return [*reversed(groups), before]


class Unfreezing:
    """Opens one more group every ``every`` optimizer steps."""

    def __init__(self, model: nn.Module, every: int) -> None:
        self.groups, self.every = stages(model), every
        self.open = 0

    def at(self, step: int) -> bool:
        """Freeze and open the groups for ``step``; True when that changed something. A function of the step alone, so
        a resumed run continues with the same groups."""
        wanted = min(len(self.groups), 1 + step // self.every)
        if wanted == self.open:
            return False
        self.open = wanted
        for i, group in enumerate(self.groups):
            for parameter in group:
                parameter.requires_grad_(i < wanted)
        return True
