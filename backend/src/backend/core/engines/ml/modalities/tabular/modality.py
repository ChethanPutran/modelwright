"""The tabular modality, as registered in `backend.core.engines.ml.modalities.MODALITIES`."""

from __future__ import annotations

from backend.core.engines.ml.modalities import Modality

from .data import accepts, load_dataset
from .featurize import featurize

TABULAR = Modality(
    name="tabular", label="Tabular", accepts=accepts, load_dataset=load_dataset, featurize=featurize
)
