"""Gradient boosted trees of XGBoost and LightGBM as Model Studio estimators."""

from __future__ import annotations

from pydantic import Field

from backend.core.engines.model_studio.estimator_config import MAX_TREES, EstimatorConfig
from backend.core.engines.model_studio.estimators import EstimatorDef, define


class XGBoostConfig(EstimatorConfig):
    n_estimators: int = Field(default=100, ge=1, le=MAX_TREES, description="Boosting rounds")
    learning_rate: float = Field(default=0.3, ge=1e-6, le=10.0, description="Shrinkage of each round")
    max_depth: int = Field(default=6, ge=1, le=100, description="Depth of each tree")
    subsample: float = Field(default=1.0, ge=0.1, le=1.0, description="Share of rows used by each tree")
    random_state: int = Field(default=0, ge=0, description="Seed")


class LightGBMConfig(EstimatorConfig):
    n_estimators: int = Field(default=100, ge=1, le=MAX_TREES, description="Boosting rounds")
    learning_rate: float = Field(default=0.1, ge=1e-6, le=10.0, description="Shrinkage of each round")
    num_leaves: int = Field(default=31, ge=2, description="Leaves per tree")
    max_depth: int = Field(default=-1, ge=-1, le=100, description="Depth limit (-1 = none)")
    random_state: int = Field(default=0, ge=0, description="Seed")


DEFINITIONS: list[EstimatorDef] = [
    define(
        "boost.XGBClassifier",
        "XGBoost classifier",
        "Gradient boosted trees",
        "classifier",
        XGBoostConfig,
        "xgboost",
        "XGBClassifier",
    ),
    define(
        "boost.XGBRegressor",
        "XGBoost regressor",
        "Gradient boosted trees",
        "regressor",
        XGBoostConfig,
        "xgboost",
        "XGBRegressor",
    ),
    define(
        "boost.LGBMClassifier",
        "LightGBM classifier",
        "Gradient boosted trees",
        "classifier",
        LightGBMConfig,
        "lightgbm",
        "LGBMClassifier",
        fixed={"verbose": -1},
    ),
    define(
        "boost.LGBMRegressor",
        "LightGBM regressor",
        "Gradient boosted trees",
        "regressor",
        LightGBMConfig,
        "lightgbm",
        "LGBMRegressor",
        fixed={"verbose": -1},
    ),
]
