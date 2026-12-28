"""Knowledge distillation for supervised graph training: a student learns from a teacher as well as from the labels.

Three kinds (``DistillSettings.kind``):

- ``logits``: a trained model is the teacher. The loss is ``(1 - alpha) * task + alpha * T^2 * KL(teacher || student)``
  on outputs softened by the temperature ``T`` (Hinton et al., 2015); a regression student matches the teacher's
  outputs with squared error instead.
- ``features``: the student's output at a graph node also imitates the teacher's at one of its nodes (FitNets, Romero
  et al., 2015): ``(1 - alpha) * task + alpha * MSE``. A learned layer maps the student's width to the teacher's when
  they differ; it helps training only and is not part of the saved model.
- ``self``: the teacher is a moving average of the student itself (mean teacher), so no trained model is needed.

The teacher sees each batch as it would have during its own training: inputs normalised with the student's statistics
are moved to the teacher's. The teacher is frozen and runs without gradients.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from backend.core.engines.ml.modalities.data import DataError, DataSpec
from backend.core.engines.ml.runtime import graph_runtime

KINDS = ("off", "logits", "features", "self")
IMAGE_RANK = 4  # [B, C, H, W]: a feature map is matched per channel


@dataclass
class DistillSettings:
    kind: str = "off"  # one of KINDS
    teacher_path: str = ""  # a trained graph model folder (logits, features)
    alpha: float = 0.5  # weight of what the teacher says; 1 - alpha goes to the labels
    temperature: float = 2.0  # softens both outputs (logits, self)
    features: str = ""  # 'student_node:teacher_node' (features)
    decay: float = 0.99  # how slowly the moving-average teacher follows the student (self)

    @property
    def on(self) -> bool:
        return self.kind != "off"


def _node_pair(text: str) -> tuple[str, str]:
    student, sep, teacher = text.partition(":")
    if not sep or not student.strip() or not teacher.strip():
        raise DataError(f"Feature distillation needs 'student_node:teacher_node', not {text!r}")
    return student.strip(), teacher.strip()


def _module_of(model: nn.Module, node: str, whose: str) -> nn.Module:
    try:
        return model.get_submodule(node)
    except AttributeError:
        raise DataError(f"The {whose} graph has no layer node {node!r} to take features from") from None


class _Capture:
    """The output of one module at the last forward pass."""

    def __init__(self, module: nn.Module) -> None:
        self.value: torch.Tensor | None = None
        self.handle = module.register_forward_hook(self._keep)

    def _keep(self, _module: nn.Module, _inputs: Any, output: Any) -> None:
        self.value = output[0] if isinstance(output, tuple) else output


def _stats(values: list[float] | None, like: torch.Tensor, default: float) -> torch.Tensor:
    """Per-feature (or per-channel) statistics shaped to broadcast over a batch like ``like``; ``default`` without any."""
    values = values or [default]
    shape = [1, len(values)] + [1] * (like.dim() - 2)
    return torch.tensor(values, dtype=like.dtype, device=like.device).reshape(shape)


class Distiller:
    """The teacher, the extra loss and the training aids of one run; ``aids`` holds the parameters to optimise too."""

    def __init__(self, settings: DistillSettings, student: nn.Module, spec: DataSpec, device: torch.device) -> None:
        if settings.kind not in KINDS:
            raise DataError(f"Unknown distillation {settings.kind!r}; use one of {', '.join(KINDS)}")
        if not 0 < settings.alpha <= 1 or settings.temperature <= 0 or not 0 < settings.decay < 1:
            raise DataError("Distillation needs 0 < alpha <= 1, a temperature above 0 and 0 < decay < 1")
        self.settings, self.spec, self.device = settings, spec, device
        self.aids = nn.ModuleDict()
        self.teacher_spec: dict[str, Any] = {}
        self.teacher_parameters = 0
        self.captures: tuple[_Capture, _Capture] | None = None
        if settings.kind == "self":
            self.teacher: nn.Module = copy.deepcopy(student).eval()
        else:
            self.teacher = self._load_teacher(settings.teacher_path)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        if settings.kind == "features":
            student_node, teacher_node = _node_pair(settings.features)
            self.captures = (
                _Capture(_module_of(student, student_node, "student")),
                _Capture(_module_of(self.teacher, teacher_node, "teacher")),
            )

    @property
    def picks_the_epoch(self) -> bool:
        """Whether the kept epoch is the one with the lowest distillation loss. Judged by the labels alone, a student
        that rightly follows its teacher rather than wrong labels would lose to an untrained one."""
        return self.settings.kind == "logits"

    def _load_teacher(self, path: str) -> nn.Module:
        if not path:
            raise DataError(f"{self.settings.kind} distillation needs a teacher: a trained graph model")
        try:
            loaded = graph_runtime.load(Path(path))
        except graph_runtime.GraphInputError as exc:
            raise DataError(f"The teacher cannot be loaded: {exc}") from exc
        if not isinstance(loaded.model, nn.Module):
            raise DataError("The teacher must be a PyTorch graph model, not an ONNX or scikit-learn export")
        teacher_task = loaded.spec.get("task")
        if teacher_task != self.spec.task:
            raise DataError(f"The teacher does {teacher_task} and the student {self.spec.task}; they must do the same")
        if self.spec.task == "classification" and list(loaded.classes) != list(self.spec.classes):
            raise DataError(
                f"The teacher knows the classes {loaded.classes} and the data has {self.spec.classes}; they must match"
            )
        self.teacher_spec = loaded.spec
        self.teacher_parameters = sum(p.numel() for p in loaded.model.parameters())
        return loaded.model.to(self.device).eval()

    def _teacher_inputs(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` normalised as the student's data was, normalised as the teacher's was instead."""
        if self.settings.kind == "self" or not x.is_floating_point():
            return x
        mean, std = self.teacher_spec.get("mean") or [], self.teacher_spec.get("std") or []
        if (list(self.spec.mean), list(self.spec.std)) == (list(mean), list(std)):
            return x
        raw = x * _stats(self.spec.std, x, 1.0) + _stats(self.spec.mean, x, 0.0)
        return (raw - _stats(mean, x, 0.0)) / _stats(std, x, 1.0)

    def check(self, x: torch.Tensor, student_out: torch.Tensor) -> None:
        """Fail early, with a readable message, when the teacher cannot read the data or answers in another shape. Call
        it right after a student forward pass on ``x`` and before the optimizer is built: it makes the aids."""
        try:
            with torch.no_grad():
                out = self._teacher(x)
        except RuntimeError as exc:
            raise DataError(f"The teacher cannot read this data (it was trained on other inputs): {exc}") from exc
        if (self.spec.task == "classification" and out.shape != student_out.shape) or (
            out.numel() != student_out.numel()
        ):
            raise DataError(f"The teacher answers {tuple(out.shape)} and the student {tuple(student_out.shape)}")
        if self.captures is not None:
            self._projector(self.captures[0].value, self.captures[1].value)

    def _teacher(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = graph_runtime.first_output(self.teacher(self._teacher_inputs(x)))
        return out

    def _projector(self, mine: torch.Tensor | None, theirs: torch.Tensor | None) -> nn.Module:
        """The layer that maps the student's features to the teacher's width (made on first use)."""
        if mine is None or theirs is None:
            raise DataError("A feature node produced no output; pick layer nodes that the forward pass runs")
        if "projector" not in self.aids:
            axis = 1 if mine.dim() == IMAGE_RANK else -1
            other = [d for i, d in enumerate(mine.shape) if i != axis % mine.dim()]
            if other != [d for i, d in enumerate(theirs.shape) if i != axis % theirs.dim()]:
                raise DataError(
                    f"The student's features are {tuple(mine.shape)} and the teacher's {tuple(theirs.shape)}; only "
                    "their width may differ"
                )
            width_in, width_out = mine.shape[axis], theirs.shape[axis]
            layer: nn.Module = nn.Identity()
            if width_in != width_out:
                layer = nn.Conv2d(width_in, width_out, 1) if axis == 1 else nn.Linear(width_in, width_out)
            self.aids["projector"] = layer.to(self.device)
        return self.aids["projector"]

    def loss(self, x: torch.Tensor, student_out: torch.Tensor, task_loss: torch.Tensor) -> torch.Tensor:
        """The training loss of a batch: the task's mixed with what the teacher says (call right after the student's
        forward pass on ``x``)."""
        alpha = self.settings.alpha
        with torch.no_grad():
            teacher_out = self._teacher(x)
        if self.captures is not None:
            mine, theirs = self.captures[0].value, self.captures[1].value
            if mine is None or theirs is None:
                raise GraphTrainingError(f"The layers {self.settings.features} did not run in this forward pass")
            imitation = nn.functional.mse_loss(self._projector(mine, theirs)(mine), theirs.detach())
            return (1 - alpha) * task_loss + alpha * imitation
        if self.spec.task == "classification":
            t = self.settings.temperature
            soft = nn.functional.kl_div(
                nn.functional.log_softmax(student_out / t, dim=-1),
                nn.functional.log_softmax(teacher_out.float() / t, dim=-1),
                reduction="batchmean",
                log_target=True,
            )
            return (1 - alpha) * task_loss + alpha * t * t * soft
        return (1 - alpha) * task_loss + alpha * nn.functional.mse_loss(
            student_out, teacher_out.reshape(student_out.shape)
        )

    @torch.no_grad()
    def after_step(self, student: nn.Module) -> None:
        """Move the moving-average teacher towards the student (self)."""
        if self.settings.kind != "self":
            return
        d = self.settings.decay
        for mine, average in zip(student.state_dict().values(), self.teacher.state_dict().values(), strict=True):
            if average.dtype.is_floating_point:
                average.mul_(d).add_(mine.detach(), alpha=1 - d)
            else:
                average.copy_(mine)

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {"aids": self.aids.state_dict()}
        if self.settings.kind == "self":
            state["teacher"] = self.teacher.state_dict()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "teacher" in state:
            self.teacher.load_state_dict(state["teacher"])
        if state.get("aids"):
            self.aids.load_state_dict(state["aids"])

    def record(self, student_parameters: int) -> dict[str, Any]:
        """What the run's result says about the distillation."""
        s = self.settings
        out: dict[str, Any] = {"kind": s.kind, "alpha": s.alpha}
        if s.kind in ("logits", "self"):
            out["temperature"] = s.temperature
        if s.kind == "self":
            out["decay"] = s.decay
        else:
            out["teacher_path"] = s.teacher_path
            out["teacher_parameters"] = self.teacher_parameters
            out["compression"] = round(self.teacher_parameters / max(1, student_parameters), 2)
        if s.kind == "features":
            out["features"] = s.features
        return out


class WithAids(nn.Module):
    """The student and the distillation aids under one module, so one optimizer trains both; only ``model`` is saved."""

    def __init__(self, model: nn.Module, aids: nn.Module) -> None:
        super().__init__()
        self.model, self.aids = model, aids
