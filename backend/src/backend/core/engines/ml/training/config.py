"""Training stage config: the single source of its defaults and limits."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, Self

import torch
from pydantic import BaseModel, Field, field_validator, model_validator

from backend.core.engines.ml.training.options import DistributedConfig, OptimExtras


class OptimizerType(StrEnum):
    ADAM = "adam"
    ADAMW = "adamw"
    SGD = "sgd"
    RMSPROP = "rmsprop"
    ADAGRAD = "adagrad"
    ADAMAX = "adamax"
    NADAM = "nadam"
    RADAM = "radam"
    MUON = "muon"
    ADAFACTOR = "adafactor"


class SchedulerType(StrEnum):
    LINEAR = "linear"
    COSINE = "cosine"
    CONSTANT = "constant"


class TrainingTaskType(StrEnum):
    TEXT_CLASSIFICATION = "text_classification"
    SEQUENCE_LABELING = "sequence_labeling"
    QUESTION_ANSWERING = "question_answering"
    LANGUAGE_MODELING = "language_modeling"


class TrainingTaskConfig(BaseModel):
    """Configuration for a specific training task"""
    task_name: str
    parameters: dict[str, Any] = Field(default_factory=dict)


@dataclass
class TrainingParameters:
    """Training configuration dataclass"""

    # Model parameters
    model_name: str = "bert-base-uncased"
    model_type: str = "bert"

    # Training hyperparameters
    learning_rate: float = 2e-5
    num_epochs: int = 3
    batch_size: int = 16
    eval_batch_size: int = 32

    # Optimizer settings
    optimizer: OptimizerType = OptimizerType.ADAMW
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8

    # Scheduler settings
    scheduler: SchedulerType = SchedulerType.LINEAR
    warmup_steps: int = 0
    warmup_ratio: float = 0.0

    # Regularization
    dropout: float = 0.1
    attention_dropout: float = 0.1

    # Gradient settings
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 1

    # Data parameters
    max_seq_length: int = 512
    pad_to_max_length: bool = False

    # Validation
    eval_steps: int = 500
    save_steps: int = 1000
    logging_steps: int = 100

    # Mixed precision
    fp16: bool = False
    fp16_opt_level: str = "O1"

    # Checkpointing
    output_dir: str = "./outputs"
    overwrite_output_dir: bool = True
    save_total_limit: int | None = 3

    # Early stopping
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.01

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary"""
        return {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "learning_rate": self.learning_rate,
            "num_epochs": self.num_epochs,
            "batch_size": self.batch_size,
            "eval_batch_size": self.eval_batch_size,
            "optimizer": self.optimizer.value,
            "weight_decay": self.weight_decay,
            "scheduler": self.scheduler.value,
            "warmup_steps": self.warmup_steps,
            "max_seq_length": self.max_seq_length,
            "fp16": self.fp16,
            "output_dir": self.output_dir,
        }


class TrainingConfig(OptimExtras, DistributedConfig):
    """Training configuration model (optimisation extras and distribution options come from the mixins)"""
    device: str = Field(
        default="cuda" if torch.cuda.is_available() else "cpu",
        description="Device for training",
    )
    error_function: str = Field(
        default="cross_entropy",
        description="Loss function for training",
    )
    recipe: str = Field(
        default="", description="Id of a training recipe; its settings, model and dataset are applied at run start"
    )
    recipe_revision: str = Field(default="latest", description="'latest', or the recipe revision number to pin")
    optimizer: Literal[
        "adamw", "adam", "sgd", "rmsprop", "adagrad", "adamax", "nadam", "radam", "muon", "adafactor"
    ] = Field(
        default="adamw",
        description="Torch optimizers (sgd uses momentum 0.9). muon steps the weight matrices with Muon and the rest with "
        "adamw, at the learning rate of adamw; adafactor is for language models only",
    )
    batch_size: int = Field(default=8, ge=1, le=128, description="Batch size for training")
    learning_rate: float = Field(
        default=5e-5, ge=1e-6, le=1.0, description="Learning rate for training"
    )
    num_epochs: int = Field(
        default=3, ge=1, le=1000, description="Number of epochs for training (small datasets need hundreds)"
    )
    max_length: int = Field(
        default=128, ge=16, le=4096, description="Tokens per training block"
    )
    modality: str = Field(default="text", description="What the data is; see ml.modalities; tabular and image train through a custom graph")
    learning_task: str = Field(default="", description="What is predicted (see ml.tasks); empty = inferred from the model family and data")
    init: str = Field(default="auto", description="pretrained | scratch | auto (scratch when a tokenizer from the pipeline is given and no model name)")
    tokenizer_path: str = Field(default="", description="Tokenizer directory (e.g. from the tokenization step)")
    max_steps: int = Field(default=200, ge=0, description="Cap on optimisation steps (0 = epochs decide)")
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=128)
    gradient_checkpointing: bool = Field(
        default=False,
        description="Language models: recompute activations in the backward pass: much less memory, about a third slower",
    )
    n_layer: int = Field(default=2, ge=1, le=48, description="Layers (scratch models)")
    n_head: int = Field(default=4, ge=1, le=64, description="Attention heads (scratch models)")
    n_embd: int = Field(default=128, ge=16, le=8192, description="Hidden size (scratch models)")
    validation_split: float = Field(default=0.1, ge=0, le=0.5)
    sample_prompts: list[str] = Field(default_factory=list, description="Prompts for sample generations after training")
    seed: int = Field(default=42, ge=0, lt=2**32, description="Initialisation, shuffling, augmentation and dropout")
    data_seed: int | None = Field(
        default=None, ge=0, lt=2**32,
        description="Which rows are held out for validation (empty = the seed). Runs with the same data seed are evaluated on the same rows, so they can be compared across seeds",
    )
    # Vision-language model (modality "image_text", model family "vlm"): LoRA on the language side (D24 §5).
    vlm_prompt: str = Field(
        default="Describe this image briefly.", max_length=500, description="The question each image is asked; its caption is the answer"
    )
    lora_r: int = Field(default=8, ge=1, le=256, description="LoRA rank of the language side's attention and MLP layers")
    lora_alpha: int = Field(default=16, ge=1, le=1024, description="LoRA scaling")
    lora_dropout: float = Field(default=0.05, ge=0, le=0.9, description="LoRA dropout")
    train_projector: bool = Field(default=True, description="Also train the layers that map image features into the language model")
    # Custom graph (Model Studio) training; used when the model family is "graph".
    model_graph: str = Field(default="", description="Saved Model Studio graph id (mg_...)")
    graph_revision: str = Field(default="", description="Graph revision hash (empty = the saved working copy)")
    graph_artifact: str = Field(
        default="", description="Pinned graph from an upstream Model Graph step (mg_...@sha256:...); wins over model_graph"
    )
    normalization_path: str = Field(
        default="", description="Fitted feature statistics from a Featurize step (tabular graphs); empty = fitted on the train split here"
    )
    graph_task: str = Field(default="auto", description="auto | classification | regression | a training program: gan | vae | diffusion | language_modeling | masked_language_modeling | records (several named inputs) | seq2seq (ml.training.programs)")
    latent_space: bool = Field(
        default=False,
        description="Generate the codes of a trained autoencoder or tokenizer instead of pixels, which is several times "
        "faster. Token generation always needs it",
    )
    autoencoder: str = Field(
        default="", description="Folder of a model trained with the VAE program, or the tokenizer program for token generation; from an earlier training step when empty"
    )
    second_autoencoder: str = Field(
        default="", description="For multimodal tokens with two kinds of files (a clip and its sound): the tokenizer of the second; from an earlier training step when empty"
    )
    # A run assembled from components (model family "components", D29 §5).
    data_source: str = Field(default="", description="Reads the examples from the dataset")
    preprocess_components: list[str] = Field(default_factory=list, description="Applied to each example, in order")
    model_component: str = Field(default="", description="The model that is built and trained")
    loss_component: str = Field(default="cross_entropy", description="What training lowers")
    metric_components: list[str] = Field(default_factory=list, description="Scored on the validation examples")
    decode_component: str = Field(
        default="", description="How the deployed model answers; empty = class probabilities or the model's numbers"
    )
    shuffle_buffer: int = Field(
        default=10_000, ge=1, description="A source read as it goes is shuffled among this many examples at a time"
    )
    component_options: str = Field(
        default="",
        description="Settings of the components as component.option=value, separated by commas, e.g. lines.width=32",
    )
    program_options: str = Field(
        default="", description="Settings of a generative program as 'key=value,...': beta (VAE), timesteps (diffusion), steps and time_scale (flow matching), discriminator_steps (GAN), keep and temperature (token generation), parts and order (multimodal tokens)"
    )
    distillation: Literal["off", "logits", "features", "self"] = Field(
        default="off",
        description="Graphs that classify or predict numbers: learn from a teacher as well as from the labels. logits: match "
        "a trained model's softened outputs; features: match its values at one layer; self: match a moving average of the model itself",
    )
    teacher_model: str = Field(
        default="", description="Folder of the trained graph model that teaches (logits, features); from an earlier training step when empty"
    )
    distill_alpha: float = Field(default=0.5, gt=0, le=1, description="Weight of the teacher; the labels get the rest")
    distill_temperature: float = Field(
        default=2.0, gt=0, le=100, description="Softens the outputs of both models, so the teacher's second choices count too"
    )
    distill_features: str = Field(
        default="", description="Layers to match, as 'student_node:teacher_node' (node ids in Model Studio)"
    )
    distill_decay: float = Field(
        default=0.99, gt=0, lt=1, description="Self-distillation: how slowly the averaged teacher follows the model"
    )
    target_column: str = Field(default="", description="Label column for CSV/Parquet data (empty = last column)")
    cv_folds: int = Field(default=0, ge=0, le=20, description="Estimator graphs (scikit-learn): k-fold cross-validation on the training split (0 = off)")
    weight_decay: float = Field(default=0.01, ge=0, le=1, description="AdamW weight decay")
    scheduler: Literal["cosine", "linear", "constant"] = Field(default="cosine", description="Learning-rate schedule after warmup")
    warmup_ratio: float = Field(default=0.05, ge=0, le=0.5, description="Share of steps spent warming the learning rate up (LM)")
    grad_clip: float = Field(default=1.0, ge=0, le=100, description="Gradient norm clip (0 = off)")
    early_stopping_patience: int = Field(default=3, ge=0, le=100, description="Validations without improvement before stopping: epochs for graphs, evaluations for LMs (0 = off)")
    target_metric: Literal[
        "", "eval_loss", "eval_perplexity", "val_loss", "val_accuracy", "val_macro_f1", "val_macro_precision",
        "val_macro_recall", "val_weighted_f1", "val_rmse", "val_mae", "val_r2",
    ] = Field(default="", description="Stop as soon as this evaluation metric reaches the target (eval_* for language models, val_* for graph models; empty = no target). The step's budget (max steps or epochs) still applies")
    target_op: Literal["<=", ">="] = Field(default="<=", description="Compare the metric with the target value: at most or at least")
    target_value: float = Field(default=0.0, description="Target value of the metric")
    mixed_precision: Literal["no", "fp16", "bf16"] = Field(default="no", description="Mixed precision (language models and graphs); fp16 needs a GPU, bf16 works on CPU too")
    checkpoint_steps: int = Field(default=0, ge=0, description="LM: save a checkpoint every N steps (0 = only when the step is stopped); graphs use checkpoint_every_epochs")
    checkpoint_every_epochs: int = Field(default=1, ge=0, le=1000, description="Graphs: write the resumable checkpoint every N epochs (0 = only when the step is stopped or preempted)")
    save_total_limit: int = Field(default=2, ge=1, le=50, description="Checkpoints kept while training (LM), when no retention policy applies")
    checkpoint_retention: Literal["project", "step"] = Field(default="project", description="Which checkpoints survive the step: the project's retention policy (Checkpoints screen) or the settings of this step")
    keep_best: int = Field(default=0, ge=0, le=50, description="Keep the N best checkpoints by keep_best_metric (graphs keep a copy of each checkpoint for this, in checkpoints/checkpoint-<step>/)")
    keep_best_metric: str = Field(default="val_loss", description="Metric that ranks checkpoints for keep_best; lower is better for losses and perplexity, higher for the others")
    keep_last: bool = Field(default=False, description="Keep the newest checkpoint after the step completes, so it can be resumed or trained further")
    resume_from: str = Field(default="", description="Output folder of a stopped training step: continue from its last checkpoint")
    additional_params: TrainingParameters = Field(
        default_factory=TrainingParameters,
        description="Additional parameters for training",
    )
    output_model_path: str | None = None
    task: TrainingTaskConfig = Field(
        default_factory=lambda: TrainingTaskConfig(task_name="text_classification"),
        description="Configuration for the training task",
    )

    @model_validator(mode="after")
    def _muon_needs_whole_matrices(self) -> Self:
        if self.optimizer == "muon" and self.is_distributed and self.distributed_strategy != "ddp":
            raise ValueError(
                f"muon needs whole weight matrices and {self.distributed_strategy} splits them; use ddp or adamw"
            )
        return self

    @field_validator("data_seed", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: Any) -> Any:
        """The form sends an emptied number field as an empty string."""
        return None if value == "" else value
