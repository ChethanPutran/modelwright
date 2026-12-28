"""The built-in supervised trainer as a registered training program (ml/training/programs.py).

It owns its loop (``kind="runner"``): this adapter maps the shared ``ProgramParams`` onto its parameter class, so every
program is started the same way. Behaviour is that of ``train_graph``.
"""

from __future__ import annotations

from typing import Any

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.programs import ProgramParams
from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph


def run_supervised(params: ProgramParams, hooks: RunHooks) -> dict[str, Any]:
    """Options: ``task``, ``target_column``, ``normalization_path``, ``early_stopping_patience``."""
    o = params.options
    return train_graph(
        GraphTrainingParams(
            package=params.package,
            dataset_path=params.dataset_path,
            output_dir=params.output_dir,
            task=o.get("task", "auto"),
            target_column=o.get("target_column", ""),
            optimizer=params.optimizer,
            learning_rate=params.learning_rate,
            weight_decay=params.weight_decay,
            batch_size=params.batch_size,
            num_epochs=params.num_epochs,
            max_steps=params.max_steps,
            scheduler=params.scheduler,
            grad_clip=params.grad_clip,
            early_stopping_patience=o.get("early_stopping_patience", 3),
            validation_split=params.validation_split,
            seed=params.seed,
            data_seed=params.data_seed,
            device=params.device,
            normalization_path=o.get("normalization_path", ""),
            tokenizer_path=o.get("tokenizer_path", ""),
            resume_from=params.resume_from,
            mixed_precision=params.mixed_precision,
            gradient_accumulation_steps=params.gradient_accumulation_steps,
            extras=params.extras,
            distributed=params.distributed,
        ),
        hooks,
    )
