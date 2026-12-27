"""Classical ML estimators as Model Studio components (``estimator.*``, d09 §9.x, ISS-0395 to ISS-0399).

Every neural-network component lowers to differentiable PyTorch and is trained by gradient descent. A scikit-learn
style estimator is fitted in one call and has no autograd, epochs or checkpoints, so an *estimator graph* is a separate
kind of graph that shares the editor, the palette, the shape rules and the validator but not the torch lowering:

- The graph has one input ``x`` (``float [B, F]``, the table's feature columns) and holds only ``estimator.*`` nodes in
  a single chain: zero or more transforms (scalers, PCA), then at most one model (classifier, regressor or k-means).
  Mixing with neural-network components is refused (``E-EST-001``); a graph that feeds both would need two training
  loops. The training target is not a graph port: it is the dataset's target column, like the neural-network trainer.
- Code generation emits a readable scikit-learn ``Pipeline`` (``build_model()``) plus ``run(model, x)`` returning the
  graph outputs. ``estimator_trainer`` fits it; ``ml/runtime/estimator_runtime`` serves and evaluates it.
- ``Component.count`` is 0 (n/a) because the size of a fitted estimator depends on the data; ``fitted_size`` measures
  coefficients, tree nodes or stored samples after the fit.

Estimators whose package is not installed (xgboost, lightgbm) stay in the palette as unavailable (``E-EST-004``).
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import logging
import time
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Union, get_args, get_origin

import numpy as np

from backend.core.engines.model_studio.codegen import CodegenError
from backend.core.engines.model_studio.components import (
    Component,
    Inputs,
    Param,
    Params,
    PortSpec,
    Rule,
    expect_floating,
    expect_rank,
    register,
)
from backend.core.engines.model_studio.config import GENERATOR_VERSION
from backend.core.engines.model_studio.estimator_config import (
    ElasticNetConfig,
    EstimatorConfig,
    ForestConfig,
    GaussianNBConfig,
    HistGradientBoostingConfig,
    KMeansConfig,
    KNNConfig,
    LassoConfig,
    LightGBMConfig,
    LinearRegressionConfig,
    LogisticRegressionConfig,
    MinMaxScalerConfig,
    PCAConfig,
    RidgeConfig,
    StandardScalerConfig,
    SVCConfig,
    SVRConfig,
    TreeConfig,
    XGBoostConfig,
)
from backend.core.engines.model_studio.mgir import ModelPackage, content_hash
from backend.core.engines.model_studio.shapes import Fix, ShapeEnv, ShapeError, TensorType
from backend.core.engines.model_studio.validator import GRAPH_IN, Analysis

logger = logging.getLogger(__name__)

CATEGORY = "estimator"
PREFIX = "estimator."
ESTIMATOR_CATEGORIES = [{"id": CATEGORY, "label": "Classical ML (scikit-learn)", "icon": "decisionTree"}]
COLOR = "#0d9488"
Role = Literal["classifier", "regressor", "clusterer", "transformer"]
SUPERVISED_TASK = {"classifier": "classification", "regressor": "regression"}
UNSUPERVISED_TASK = {"clusterer": "clustering", "transformer": "embedding"}
OUTPUT_PORTS: dict[str, list[str]] = {
    "classifier": ["pred", "proba"],
    "regressor": ["pred"],
    "clusterer": ["labels", "transform"],
    "transformer": ["out"],
}
# (role, port) -> the method of the fitted model that produces it
PORT_METHOD = {
    ("classifier", "pred"): "predict",
    ("classifier", "proba"): "predict_proba",
    ("regressor", "pred"): "predict",
    ("clusterer", "labels"): "predict",
    ("clusterer", "transform"): "transform",
    ("transformer", "out"): "transform",
}
DRY_RUN_ROWS = 40
DRY_RUN_FEATURES = 4
DRY_RUN_CLASSES = 3


@dataclass(frozen=True)
class EstimatorDef:
    id: str
    label: str
    summary: str
    role: Role
    config: type[EstimatorConfig]
    module: str
    cls: str
    package: str = ""  # importable name of an optional dependency ("" = scikit-learn, always there)
    pip: str = ""
    fixed: dict[str, Any] = field(default_factory=dict)  # constructor arguments that are not parameters
    scale_sensitive: bool = False

    @property
    def available(self) -> bool:
        return not self.package or importlib.util.find_spec(self.package) is not None

    @property
    def disabled_note(self) -> str:
        return "" if self.available else f"Needs the optional package {self.pip or self.package} (not installed)"


def _d(
    id_: str, label: str, summary: str, role: Role, config: type[EstimatorConfig], module: str, cls: str, **extra: Any
) -> EstimatorDef:
    return EstimatorDef(f"estimator.{id_}", label, summary, role, config, module, cls, **extra)


DEFINITIONS: list[EstimatorDef] = [
    _d(
        "prep.StandardScaler",
        "Standard scaler",
        "Centres and scales each feature column",
        "transformer",
        StandardScalerConfig,
        "sklearn.preprocessing",
        "StandardScaler",
    ),
    _d(
        "prep.MinMaxScaler",
        "Min-max scaler",
        "Scales each feature column to [0, 1]",
        "transformer",
        MinMaxScalerConfig,
        "sklearn.preprocessing",
        "MinMaxScaler",
    ),
    _d(
        "prep.PCA",
        "PCA",
        "Projects the features onto their principal components: [B, n_components]",
        "transformer",
        PCAConfig,
        "sklearn.decomposition",
        "PCA",
        scale_sensitive=True,
    ),
    _d(
        "linear.LinearRegression",
        "Linear regression",
        "Ordinary least squares",
        "regressor",
        LinearRegressionConfig,
        "sklearn.linear_model",
        "LinearRegression",
    ),
    _d(
        "linear.Ridge",
        "Ridge regression",
        "Least squares with an L2 penalty",
        "regressor",
        RidgeConfig,
        "sklearn.linear_model",
        "Ridge",
        scale_sensitive=True,
    ),
    _d(
        "linear.Lasso",
        "Lasso regression",
        "Least squares with an L1 penalty (sparse coefficients)",
        "regressor",
        LassoConfig,
        "sklearn.linear_model",
        "Lasso",
        scale_sensitive=True,
    ),
    _d(
        "linear.ElasticNet",
        "Elastic net",
        "Least squares with mixed L1 and L2 penalties",
        "regressor",
        ElasticNetConfig,
        "sklearn.linear_model",
        "ElasticNet",
        scale_sensitive=True,
    ),
    _d(
        "linear.LogisticRegression",
        "Logistic regression",
        "Linear classifier with class probabilities",
        "classifier",
        LogisticRegressionConfig,
        "sklearn.linear_model",
        "LogisticRegression",
        scale_sensitive=True,
    ),
    _d(
        "tree.DecisionTreeClassifier",
        "Decision tree classifier",
        "A single classification tree",
        "classifier",
        TreeConfig,
        "sklearn.tree",
        "DecisionTreeClassifier",
    ),
    _d(
        "tree.DecisionTreeRegressor",
        "Decision tree regressor",
        "A single regression tree",
        "regressor",
        TreeConfig,
        "sklearn.tree",
        "DecisionTreeRegressor",
    ),
    _d(
        "ensemble.RandomForestClassifier",
        "Random forest classifier",
        "Bagged classification trees",
        "classifier",
        ForestConfig,
        "sklearn.ensemble",
        "RandomForestClassifier",
    ),
    _d(
        "ensemble.RandomForestRegressor",
        "Random forest regressor",
        "Bagged regression trees",
        "regressor",
        ForestConfig,
        "sklearn.ensemble",
        "RandomForestRegressor",
    ),
    _d(
        "ensemble.HistGradientBoostingClassifier",
        "Gradient boosting classifier",
        "Histogram-based gradient boosted trees (scikit-learn)",
        "classifier",
        HistGradientBoostingConfig,
        "sklearn.ensemble",
        "HistGradientBoostingClassifier",
    ),
    _d(
        "ensemble.HistGradientBoostingRegressor",
        "Gradient boosting regressor",
        "Histogram-based gradient boosted trees (scikit-learn)",
        "regressor",
        HistGradientBoostingConfig,
        "sklearn.ensemble",
        "HistGradientBoostingRegressor",
    ),
    _d(
        "boost.XGBClassifier",
        "XGBoost classifier",
        "Gradient boosted trees (optional xgboost package)",
        "classifier",
        XGBoostConfig,
        "xgboost",
        "XGBClassifier",
        package="xgboost",
        pip="xgboost",
    ),
    _d(
        "boost.XGBRegressor",
        "XGBoost regressor",
        "Gradient boosted trees (optional xgboost package)",
        "regressor",
        XGBoostConfig,
        "xgboost",
        "XGBRegressor",
        package="xgboost",
        pip="xgboost",
    ),
    _d(
        "boost.LGBMClassifier",
        "LightGBM classifier",
        "Gradient boosted trees (optional lightgbm package)",
        "classifier",
        LightGBMConfig,
        "lightgbm",
        "LGBMClassifier",
        package="lightgbm",
        pip="lightgbm",
        fixed={"verbose": -1},
    ),
    _d(
        "boost.LGBMRegressor",
        "LightGBM regressor",
        "Gradient boosted trees (optional lightgbm package)",
        "regressor",
        LightGBMConfig,
        "lightgbm",
        "LGBMRegressor",
        package="lightgbm",
        pip="lightgbm",
        fixed={"verbose": -1},
    ),
    _d(
        "svm.SVC",
        "Support vector classifier",
        "Kernel SVM with class probabilities",
        "classifier",
        SVCConfig,
        "sklearn.svm",
        "SVC",
        scale_sensitive=True,
    ),
    _d(
        "svm.SVR",
        "Support vector regressor",
        "Kernel support vector regression",
        "regressor",
        SVRConfig,
        "sklearn.svm",
        "SVR",
        scale_sensitive=True,
    ),
    _d(
        "neighbors.KNeighborsClassifier",
        "k-NN classifier",
        "Majority vote of the nearest training rows",
        "classifier",
        KNNConfig,
        "sklearn.neighbors",
        "KNeighborsClassifier",
        scale_sensitive=True,
    ),
    _d(
        "neighbors.KNeighborsRegressor",
        "k-NN regressor",
        "Average of the nearest training rows",
        "regressor",
        KNNConfig,
        "sklearn.neighbors",
        "KNeighborsRegressor",
        scale_sensitive=True,
    ),
    _d(
        "bayes.GaussianNB",
        "Gaussian naive Bayes",
        "Classifier assuming independent normal features",
        "classifier",
        GaussianNBConfig,
        "sklearn.naive_bayes",
        "GaussianNB",
    ),
    _d(
        "cluster.KMeans",
        "k-means",
        "Clusters rows; outputs the cluster index and the distance to each centre",
        "clusterer",
        KMeansConfig,
        "sklearn.cluster",
        "KMeans",
        scale_sensitive=True,
    ),
]
BY_ID = {d.id: d for d in DEFINITIONS}


def is_estimator_op(op: str) -> bool:
    return op.split("@", 1)[0].startswith(PREFIX)


def is_estimator_package(package: ModelPackage) -> bool:
    """True when any node of the package is an estimator (the package is then an estimator graph)."""
    return any(is_estimator_op(n.op) for d in package.definitions.values() for n in d.nodes)


# ------------------------------------------------------------------------------------------------------------------
# Parameters and constructors
# ------------------------------------------------------------------------------------------------------------------


def _params(config: type[EstimatorConfig]) -> list[Param]:
    """Component parameters from a config model: the model is the only place that names a default or a limit."""
    out: list[Param] = []
    for name, f in config.model_fields.items():
        ann = f.annotation
        minimum = next((m.ge for m in f.metadata if hasattr(m, "ge")), None)
        maximum = next((m.le for m in f.metadata if hasattr(m, "le")), None)
        options: list[str] | None = None
        if get_origin(ann) is Literal:
            kind, options = "enum", [str(v) for v in get_args(ann)]
        elif get_origin(ann) in (Union, types.UnionType):
            kind = "optional_int"
        elif ann is bool:
            kind = "bool"
        elif ann is int:
            kind = "int"
        elif ann is float:
            kind = "float"
        else:  # a config field the editor cannot render is a bug here, not a user error
            raise TypeError(f"{config.__name__}.{name}: unsupported parameter type {ann!r}")
        out.append(Param(name, kind, f.default, minimum, maximum, options, f.description or ""))
    return out


def constructor_kwargs(d: EstimatorDef, p: Params) -> dict[str, Any]:
    """Every constructor argument of the estimator for these (normalised) parameters."""
    kwargs = {k: (None if v == "none" else v) for k, v in p.items()}
    return {**kwargs, **d.fixed}


def _library_defaults(d: EstimatorDef) -> dict[str, Any]:
    """The library's own constructor defaults (empty when the package is not installed: every argument is shown)."""
    if not d.available:
        return {}
    signature = inspect.signature(getattr(importlib.import_module(d.module), d.cls).__init__)
    return {n: p.default for n, p in signature.parameters.items() if p.default is not inspect.Parameter.empty}


def _visible(d: EstimatorDef, p: Params) -> dict[str, Any]:
    """The arguments the generated code shows: those that differ from the library's default, plus the seed. The
    parameter defaults of ``estimator_config`` can differ from the library's (k-means ``n_init``), so the comparison is
    with the library, which keeps the code equal to the fitted estimator."""
    library = _library_defaults(d)
    return {
        k: v for k, v in constructor_kwargs(d, p).items() if k == "random_state" or k not in library or library[k] != v
    }


def constructor(d: EstimatorDef, p: Params) -> str:
    return f"{d.cls}({', '.join(f'{k}={v!r}' for k, v in _visible(d, p).items())})"


def instantiate(d: EstimatorDef, p: Params) -> Any:
    if not d.available:
        raise ImportError(d.disabled_note)
    return getattr(importlib.import_module(d.module), d.cls)(**constructor_kwargs(d, p))


# ------------------------------------------------------------------------------------------------------------------
# Components
# ------------------------------------------------------------------------------------------------------------------


def _rule(d: EstimatorDef) -> Rule:
    def rule(env: ShapeEnv, p: Params, i: Inputs) -> dict[str, TensorType]:
        x = i["x"]
        expect_rank(x, (2,), "x", "[B, F]")
        expect_floating(x, "x", d.label)
        batch = x.shape[0]
        if d.role == "classifier":
            return {"pred": TensorType("int64", (batch,)), "proba": TensorType("float32", (batch, env.symbol("C")))}
        if d.role == "regressor":
            return {"pred": TensorType("float32", (batch,))}
        if d.role == "clusterer":
            return {
                "labels": TensorType("int64", (batch,)),
                "transform": TensorType("float32", (batch, env.dim(p["n_clusters"]))),
            }
        if d.cls != "PCA":
            return {"out": x}
        features = env.concrete(x.shape[1])
        if features is not None and p["n_components"] > features:
            raise ShapeError(
                "E-SHAPE-002",
                f"{d.label} keeps n_components = {p['n_components']} but input x has only {features} feature columns",
                port="x",
                fixes=[
                    Fix(
                        f"Set n_components to {features}",
                        {"type": "set_param", "param": "n_components", "value": features},
                    )
                ],
            )
        return {"out": TensorType("float32", (batch, env.dim(p["n_components"])))}

    return rule


def _call(d: EstimatorDef) -> Any:
    def call(p: Params, ins: dict[str, str], ref: str) -> str:
        method = "transform" if d.role == "transformer" else "predict"
        return f"{ref}.{method}({ins['x']})"

    return call


def _member(d: EstimatorDef) -> Callable[[Params], str]:
    return lambda p: constructor(d, p)


def _component(d: EstimatorDef) -> Component:
    params = _params(d.config)
    return Component(
        id=d.id,
        version=1,
        category=CATEGORY,
        label=d.label,
        summary=d.summary,
        inputs=[PortSpec("x", "floating", "[B, F]")],
        outputs=list(OUTPUT_PORTS[d.role]),
        params=params,
        rule=_rule(d),
        count=lambda p: 0,  # n/a: the size depends on the fitted data (fitted_size)
        member=_member(d),
        call=_call(d),
        docs_url=f"https://scikit-learn.org/stable/modules/generated/{d.module}.{d.cls}.html" if not d.package else "",
        color=COLOR,
        inline=[p.name for p in params if p.name != "random_state"][:2],
        available=d.available,
        disabled_note=d.disabled_note,
    )


def _register() -> None:
    register([_component(d) for d in DEFINITIONS], ESTIMATOR_CATEGORIES)


# ------------------------------------------------------------------------------------------------------------------
# Plan: the chain of an analysed estimator graph
# ------------------------------------------------------------------------------------------------------------------


@dataclass
class Step:
    node: str
    definition: EstimatorDef
    params: Params


@dataclass
class Plan:
    steps: list[Step]
    inputs: list[str]
    outputs: dict[str, tuple[str, str]]  # graph output -> (node, port)

    @property
    def final(self) -> Step:
        return self.steps[-1]

    @property
    def role(self) -> Role:
        return self.final.definition.role

    @property
    def supervised(self) -> bool:
        return self.role in SUPERVISED_TASK

    @property
    def task(self) -> str:
        return SUPERVISED_TASK.get(self.role) or UNSUPERVISED_TASK[self.role]


def plan_of(a: Analysis) -> Plan:
    """The chain of a graph that passed validation (no errors)."""
    if a.definition is None:
        raise CodegenError("The graph has no definition")
    steps = [Step(n.id, BY_ID[a.components[n.id].id], a.params[n.id]) for n in a.order]
    outputs = {name: (src.node, src.port) for name, src in a.output_sources.items()}
    return Plan(steps, [p.name for p in a.definition.inputs], outputs)


def build_pipeline(plan: Plan) -> Any:
    from sklearn.pipeline import Pipeline

    return Pipeline([(s.node, instantiate(s.definition, s.params)) for s in plan.steps])


def model_outputs(plan: Plan, model: Any, x: np.ndarray) -> dict[str, np.ndarray]:
    """The graph outputs of a fitted pipeline for features ``x`` (what the generated ``run`` does)."""
    features = model[:-1].transform(x) if len(plan.steps) > 1 else x
    final = model[-1]
    return {
        name: np.asarray(getattr(final, PORT_METHOD[(plan.role, port)])(features))
        for name, (_, port) in plan.outputs.items()
    }


# ------------------------------------------------------------------------------------------------------------------
# Validation (called by validator.analyze)
# ------------------------------------------------------------------------------------------------------------------


def check(a: Analysis) -> None:
    """Estimator-specific diagnostics (E-EST-*, W-EST-*) of a top-level analysis; no-op without estimator nodes."""
    est = [n for n in a.order if (c := a.components.get(n.id)) is not None and c.category == CATEGORY]
    if not est:
        return
    defs = {n.id: BY_ID[a.components[n.id].id] for n in est}
    for n in a.order:
        comp = a.components.get(n.id)
        if comp is not None and comp.category != CATEGORY:
            a.add(
                "E-EST-001",
                f"{n.id} ({comp.label}) is a neural-network component, and estimators are fitted without gradients, "
                "so the two cannot share a graph",
                node=n.id,
                title=f"{comp.label} cannot be mixed with estimators",
                detail="Estimators fit in one call; neural-network layers train by gradient descent. "
                "Use scalers or PCA for preprocessing, or keep the estimator and the network in separate graphs.",
            )
    models = [n for n in est if defs[n.id].role != "transformer"]
    for n in models[1:]:
        a.add(
            "E-EST-002",
            f"{n.id}: a graph holds one model; {models[0].id} is already the model",
            node=n.id,
            title="Only one model per graph",
        )
    for i, n in enumerate(est):
        if defs[n.id].role != "transformer" and i != len(est) - 1:
            a.add(
                "E-EST-002",
                f"{n.id} ({defs[n.id].label}) is a model and must be the last step",
                node=n.id,
                title="A model must be the last step",
            )
        source = a.inputs_of.get(n.id, {}).get("x")
        if source is None:
            continue
        wanted = (GRAPH_IN, None) if i == 0 else (est[i - 1].id, "out")
        if (source.node, source.port if i else None) != wanted:
            where = "the graph input" if i == 0 else f"{est[i - 1].id}:out"
            a.add(
                "E-EST-002",
                f"{n.id}: input x must come from {where}; estimator graphs are one chain",
                node=n.id,
                port="x",
                title="Estimators form one chain",
            )
    for n in est[:-1]:
        if sum(1 for e in a.edges if e and e[0].node == n.id) > 1:
            a.add("E-EST-002", f"{n.id} feeds more than one node; estimator graphs are one chain", node=n.id)
    for name, src in a.output_sources.items():
        if src.node != est[-1].id:
            a.add("E-EST-003", f"Graph output '{name}' must come from the last step ({est[-1].id})", port=name)
    if a.definition is not None and len(a.definition.inputs) != 1:
        a.add("E-EST-003", "An estimator graph has exactly one input: the feature table [B, F]")
    for n in est:
        d = defs[n.id]
        if not d.available:
            a.add(
                "E-EST-004",
                f"{n.id}: {d.disabled_note}. Install it or pick another estimator.",
                node=n.id,
                title=f"{d.label} is not available",
            )
        if "__" in n.id:
            a.add(
                "E-EST-002", f"{n.id}: node ids of estimators cannot contain '__' (scikit-learn step names)", node=n.id
            )
    scalers = [n for n in est if defs[n.id].cls in ("StandardScaler", "MinMaxScaler")]
    first_sensitive = next((n for n in est if defs[n.id].scale_sensitive), None)
    if first_sensitive is not None and not scalers:
        a.add(
            "W-EST-101",
            f"{first_sensitive.id} ({defs[first_sensitive.id].label}) is sensitive to feature scale and "
            "there is no scaler before it; features are not standardised for estimators",
            node=first_sensitive.id,
        )
    if not a.nested and "objective" in a.package.submodels:
        a.add("W-EST-102", "The objective graph is ignored: estimators optimise their own loss")


def check_task(plan: Plan, data_task: str, target: str) -> str | None:
    """The E-EST-005 message when the data's task is not the model's, else None."""
    if not plan.supervised or data_task == plan.task:
        return None
    label = plan.final.definition.label
    return (
        f"E-EST-005: {label} is a {plan.task} model, but target '{target}' looks like {data_task} data. "
        f"Pick a {data_task} estimator, choose another target column, or set the training task to {plan.task}."
    )


# ------------------------------------------------------------------------------------------------------------------
# Code generation
# ------------------------------------------------------------------------------------------------------------------


def generate(a: Analysis, factory: str = "build_model") -> dict[str, Any]:
    """Readable scikit-learn code for an estimator graph: ``build_model()`` and ``run(model, x)``."""
    if a.errors or a.definition is None:
        raise CodegenError(f"The graph has {len(a.errors)} error(s); fix them before generating code")
    plan = plan_of(a)
    digest = content_hash(a.package)
    imports: dict[str, list[str]] = {"sklearn.pipeline": ["Pipeline"]}
    for s in plan.steps:
        imports.setdefault(s.definition.module, []).append(s.definition.cls)
    lines = [
        f'"""Generated from MGIR package "{a.package.name}" ({digest[:19]}…, generator {GENERATOR_VERSION}).',
        "",
        "A scikit-learn estimator graph: fit the pipeline with model.fit(x, y) (y is ignored by transforms and k-means).",
        "Edit the graph in Model Studio and regenerate; edits to this file are not synced back.",
        '"""',
        "",
        "import numpy as np",
    ]
    lines += [f"from {m} import {', '.join(sorted(set(c)))}" for m, c in sorted(imports.items())]
    lines += [
        "",
        "",
        f"def {factory}() -> Pipeline:",
        f'    """Build "{a.package.name}" ({a.definition_name})."""',
        "    return Pipeline(",
    ]
    lines.append("        [")
    lines += [f'            ("{s.node}", {constructor(s.definition, s.params)}),' for s in plan.steps]
    lines += ["        ]", "    )", "", "", "def run(model: Pipeline, x: np.ndarray) -> dict[str, np.ndarray]:"]
    lines.append('    """The graph outputs for the feature table x ([B, F])."""')
    if len(plan.steps) > 1:
        lines.append("    features = model[:-1].transform(x)")
    else:
        lines.append("    features = x")
    lines.append("    final = model[-1]")
    items = [f'"{name}": final.{PORT_METHOD[(plan.role, port)]}(features)' for name, (_, port) in plan.outputs.items()]
    lines += ["    return {", *[f"        {item}," for item in items], "    }", ""]
    source = "\n".join(lines)
    try:
        ast.parse(source)
    except SyntaxError as exc:  # a template bug, not a user error
        raise CodegenError(f"Generated code is not valid Python (line {exc.lineno}): {exc.msg}") from exc
    return {
        "files": {"model.py": source},
        "class_name": "Pipeline",
        "content_hash": digest,
        "generator_version": GENERATOR_VERSION,
        "torch_version": None,
        "framework": "scikit-learn",
        "code_map": {},
    }


# ------------------------------------------------------------------------------------------------------------------
# Dry run and size
# ------------------------------------------------------------------------------------------------------------------


def dry_run(a: Analysis) -> dict[str, Any]:
    """Fit the pipeline on a few random rows and compare the output shapes with the static ones."""
    started = time.perf_counter()
    plan = plan_of(a)
    features = DRY_RUN_FEATURES
    in_type = a.types[(GRAPH_IN, plan.inputs[0])]
    concrete = [a.env.concrete(d) for d in in_type.shape]
    if len(concrete) == 2 and concrete[1]:  # noqa: PLR2004 ([B, F])
        features = int(concrete[1])
    k = max((s.params.get("n_clusters", 0) for s in plan.steps), default=0)
    k = max(k, max((s.params.get("n_neighbors", 0) for s in plan.steps), default=0))
    rows = max(DRY_RUN_ROWS, 2 * int(k))
    rng = np.random.default_rng(0)
    x = rng.normal(size=(rows, features))
    y = (np.arange(rows) % DRY_RUN_CLASSES) if plan.role == "classifier" else rng.normal(size=rows)
    try:
        model = build_pipeline(plan)
        model.fit(x, y)
        outputs = {name: list(v.shape) for name, v in model_outputs(plan, model, x).items()}
    except (ValueError, TypeError, ImportError) as exc:
        return {
            "ok": False,
            "device": "cpu",
            "error": f"{type(exc).__name__}: {exc}",
            "seconds": round(time.perf_counter() - started, 3),
        }
    mismatches = []
    for name, actual in outputs.items():
        static = a.types[a.output_sources[name].key]
        expected = [a.env.concrete(d) for d in static.shape]
        # the batch is the dry run's own; unknown dims (the class count) are not compared
        if any(e is not None and e != got for e, got in zip(expected[1:], actual[1:], strict=True)):
            mismatches.append({"output": name, "static": expected, "actual": actual})
    return {
        "ok": not mismatches,
        "device": "cpu",
        "outputs": outputs,
        "mismatches": mismatches,
        "seconds": round(time.perf_counter() - started, 3),
    }


def fitted_size(model: Any) -> int:
    """Stored numbers of a fitted pipeline: coefficients, tree nodes, support vectors, centres or training rows."""
    return sum(_step_size(step) for _, step in model.steps)


def _step_size(est: Any) -> int:
    total = 0
    for attr in (
        "coef_",
        "intercept_",
        "components_",
        "mean_",
        "scale_",
        "cluster_centers_",
        "support_vectors_",
        "dual_coef_",
        "theta_",
        "var_",
        "_fit_X",
        "min_",
        "data_min_",
    ):
        value = getattr(est, attr, None)
        if value is not None:
            total += int(np.size(value))
    tree = getattr(est, "tree_", None)
    if tree is not None:
        total += int(tree.node_count)
    for sub in getattr(est, "estimators_", []) or []:
        total += _step_size(sub) if not isinstance(sub, np.ndarray) else sum(_step_size(t) for t in sub.ravel())
    predictors = getattr(est, "_predictors", None)
    if predictors:
        total += sum(int(p.nodes.shape[0]) for rnd in predictors for p in rnd)
    booster = getattr(est, "booster_", None)
    if booster is not None and hasattr(booster, "num_trees"):
        total += int(booster.num_trees())
    elif hasattr(est, "get_booster"):
        try:
            total += len(est.get_booster().get_dump())
        except (ValueError, AttributeError):
            logger.debug("Could not count the trees of %s", type(est).__name__)
    return total


_register()
