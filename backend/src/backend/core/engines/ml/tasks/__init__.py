"""The task registry: what is predicted, independent of the data type.

A task owns the metrics it reports and the predict contract a deployed server answers. The text tasks and the supervised tasks Model Studio
graphs train (classification, regression, GAN) are registered; metric code lives in `metrics.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.core.engines.ml.registry import Registry

DEFAULT_TASK = "language_modeling"


@dataclass(frozen=True)
class Task:
    name: str
    label: str
    metrics: tuple[str, ...]
    predict_endpoints: tuple[str, ...]  # server routes that answer this task
    modalities: tuple[str, ...]  # modalities that can run it


TASKS: Registry[Task] = Registry("task")
TASKS.register(
    "language_modeling",
    Task("language_modeling", "Language modeling", ("loss", "perplexity", "token_accuracy"), ("/generate",), ("text",)),
)
TASKS.register(
    "masked_language_modeling",
    Task(
        "masked_language_modeling",
        "Masked language modeling",
        ("loss", "perplexity", "token_accuracy"),
        ("/fill-mask",),
        ("text",),
    ),
)
TASKS.register(
    "image_captioning",
    Task(
        "image_captioning", "Image captioning", ("loss", "perplexity", "bleu4", "cider", "exact_match"), ("/caption",), ("image_text", "multimodal")
    ),
)
TASKS.register(
    "classification",
    Task("classification", "Classification", ("loss", "accuracy", "macro_f1"), ("/predict",), ("tabular", "image", "audio", "video")),
)
TASKS.register(
    "regression",
    Task("regression", "Regression", ("loss", "mse", "rmse", "mae", "r2"), ("/predict",), ("tabular",)),
)
TASKS.register(
    "forecasting",
    Task(
        "forecasting",
        "Forecasting",
        ("loss", "mse", "rmse", "mae", "r2", "smape", "mase"),
        ("/predict",),
        ("timeseries",),
    ),
)
TASKS.register(
    "gan",
    Task("gan", "Generative adversarial network", ("generator_loss", "discriminator_loss"), (), ("image", "tabular")),
)
TASKS.register(
    "vae",
    Task("vae", "Variational autoencoder", ("loss", "recon", "kl"), (), ("image", "tabular")),
)
TASKS.register(
    "diffusion",
    Task("diffusion", "Diffusion (DDPM)", ("loss", "moment_gap"), (), ("image", "video", "tabular")),
)
TASKS.register(
    "flow_matching",
    Task("flow_matching", "Flow matching", ("loss", "moment_gap"), (), ("image", "video", "tabular")),
)
TASKS.register(
    "tokenizer",
    Task("tokenizer", "Tokenizer for pictures and clips", ("loss", "recon", "tokens_used"), (), ("image", "video")),
)
TASKS.register(
    "token_autoregressive",
    Task("token_autoregressive", "Token generation, one by one", ("loss", "moment_gap"), (), ("image", "video")),
)
TASKS.register(
    "token_masked",
    Task("token_masked", "Token generation by filling in", ("loss", "moment_gap"), (), ("image", "video")),
)


def get_task(name: str | None = None) -> Task:
    return TASKS.get((name or DEFAULT_TASK).lower())


def task_for_objective(objective: str) -> Task:
    """Map the text trainer's objective ("causal" | "masked") to its task."""
    return TASKS.get("masked_language_modeling" if objective == "masked" else "language_modeling")


def check_task(modality: str, task: str) -> None:
    """Reject a task the data type cannot run; an empty task means "infer it"."""
    if not task:
        return
    spec = get_task(task)
    if modality not in spec.modalities:
        raise ValueError(f"{spec.label} is not available for {modality} data (it runs on {', '.join(spec.modalities)})")
