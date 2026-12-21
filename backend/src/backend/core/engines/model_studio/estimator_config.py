"""Parameters of the classical estimator components (``estimator.*``): the single source of their names, defaults and
limits. The component schema served to the editor, the validator's range checks and the generated scikit-learn code
all read these models (``estimators.py``). Field types are limited to bool, int, float, a ``Literal`` and
``int | None`` because those are the parameter kinds the editor renders.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_TREES = 5000
MAX_NEIGHBORS = 1000
MAX_CLUSTERS = 1000
MAX_COMPONENTS = 10000


class EstimatorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LinearRegressionConfig(EstimatorConfig):
    fit_intercept: bool = Field(default=True, description="Learn a constant offset")


class RidgeConfig(EstimatorConfig):
    alpha: float = Field(default=1.0, ge=0.0, description="L2 penalty strength")
    fit_intercept: bool = Field(default=True, description="Learn a constant offset")


class LassoConfig(EstimatorConfig):
    alpha: float = Field(default=1.0, ge=0.0, description="L1 penalty strength")
    fit_intercept: bool = Field(default=True, description="Learn a constant offset")
    max_iter: int = Field(default=1000, ge=1, le=1_000_000, description="Coordinate descent iterations")


class ElasticNetConfig(EstimatorConfig):
    alpha: float = Field(default=1.0, ge=0.0, description="Penalty strength")
    l1_ratio: float = Field(default=0.5, ge=0.0, le=1.0, description="Share of the L1 penalty (0 = ridge, 1 = lasso)")
    fit_intercept: bool = Field(default=True, description="Learn a constant offset")
    max_iter: int = Field(default=1000, ge=1, le=1_000_000, description="Coordinate descent iterations")


class LogisticRegressionConfig(EstimatorConfig):
    C: float = Field(default=1.0, ge=1e-6, description="Inverse L2 regularisation strength (smaller = stronger)")
    max_iter: int = Field(default=200, ge=1, le=1_000_000, description="Solver iterations")
    class_weight: Literal["none", "balanced"] = Field(default="none", description="Reweight classes by frequency")
    random_state: int = Field(default=0, ge=0, description="Seed")


class TreeConfig(EstimatorConfig):
    max_depth: int | None = Field(
        default=None, ge=1, le=1000, description="Depth limit (empty = until the leaves are pure)"
    )
    min_samples_split: int = Field(default=2, ge=2, description="Samples a node needs to be split")
    min_samples_leaf: int = Field(default=1, ge=1, description="Samples every leaf keeps")
    random_state: int = Field(default=0, ge=0, description="Seed")


class ForestConfig(TreeConfig):
    n_estimators: int = Field(default=100, ge=1, le=MAX_TREES, description="Trees in the forest")


class HistGradientBoostingConfig(EstimatorConfig):
    max_iter: int = Field(default=100, ge=1, le=MAX_TREES, description="Boosting rounds")
    learning_rate: float = Field(default=0.1, ge=1e-6, le=10.0, description="Shrinkage of each round")
    max_depth: int | None = Field(default=None, ge=1, le=1000, description="Depth limit (empty = none)")
    max_leaf_nodes: int = Field(default=31, ge=2, description="Leaves per tree")
    l2_regularization: float = Field(default=0.0, ge=0.0, description="L2 penalty on leaf values")
    random_state: int = Field(default=0, ge=0, description="Seed")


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


class SVCConfig(EstimatorConfig):
    C: float = Field(default=1.0, ge=1e-6, description="Inverse regularisation strength")
    kernel: Literal["rbf", "linear", "poly", "sigmoid"] = Field(default="rbf", description="Kernel")
    gamma: Literal["scale", "auto"] = Field(default="scale", description="Kernel width")
    probability: bool = Field(default=True, description="Fit class probabilities (slower; needed for proba and AUC)")
    random_state: int = Field(default=0, ge=0, description="Seed")


class SVRConfig(EstimatorConfig):
    C: float = Field(default=1.0, ge=1e-6, description="Inverse regularisation strength")
    kernel: Literal["rbf", "linear", "poly", "sigmoid"] = Field(default="rbf", description="Kernel")
    gamma: Literal["scale", "auto"] = Field(default="scale", description="Kernel width")
    epsilon: float = Field(default=0.1, ge=0.0, description="Width of the no-penalty tube")


class KNNConfig(EstimatorConfig):
    n_neighbors: int = Field(default=5, ge=1, le=MAX_NEIGHBORS, description="Neighbours that vote")
    weights: Literal["uniform", "distance"] = Field(
        default="uniform", description="Weight neighbours equally or by 1/distance"
    )


class GaussianNBConfig(EstimatorConfig):
    var_smoothing: float = Field(default=1e-9, ge=0.0, description="Share of the largest variance added for stability")


class KMeansConfig(EstimatorConfig):
    n_clusters: int = Field(default=8, ge=1, le=MAX_CLUSTERS, description="Clusters")
    n_init: int = Field(default=10, ge=1, le=1000, description="Restarts; the best (lowest inertia) is kept")
    max_iter: int = Field(default=300, ge=1, le=100_000, description="Iterations per restart")
    random_state: int = Field(default=0, ge=0, description="Seed")


class PCAConfig(EstimatorConfig):
    n_components: int = Field(
        default=2, ge=1, le=MAX_COMPONENTS, description="Components kept (at most the feature count)"
    )
    whiten: bool = Field(default=False, description="Scale components to unit variance")
    random_state: int = Field(default=0, ge=0, description="Seed (randomised solver)")


class StandardScalerConfig(EstimatorConfig):
    with_mean: bool = Field(default=True, description="Subtract the mean")
    with_std: bool = Field(default=True, description="Divide by the standard deviation")


class MinMaxScalerConfig(EstimatorConfig):
    pass
