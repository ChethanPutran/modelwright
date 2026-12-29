"""What the vision-language trainer (the ``modelwright-vision`` plugin) and the evaluation of its models share: the
settings of a fine-tuning run, and how image-caption pairs become model inputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from backend.core.engines.ml.modalities.image_text.data import Pair
from backend.core.engines.ml.modalities.multimodal.pairs import PROMPT_KEY
from backend.core.engines.ml.runtime.vlm_runtime import DEFAULT_PROMPT, caption_images, chat_messages
from backend.core.engines.ml.training.options import DistributedConfig

if TYPE_CHECKING:
    import torch


@dataclass
class VLMTrainingParams:
    dataset_path: str
    output_dir: str
    model_name: str  # a Hub id or a local folder with the model and its processor
    prompt: str = DEFAULT_PROMPT  # what the user asks; the caption is the answer
    learning_rate: float = 1e-4
    num_epochs: float = 1.0
    max_steps: int = 200  # 0 = epochs decide
    batch_size: int = 4
    gradient_accumulation_steps: int = 1
    max_length: int = 64  # caption tokens kept
    weight_decay: float = 0.0
    warmup_ratio: float = 0.05
    scheduler: str = "cosine"  # linear | cosine | constant
    grad_clip: float = 1.0  # 0 = off
    mixed_precision: str = "no"  # no | bf16 | fp16 (GPU only)
    seed: int = 42
    data_seed: int | None = None  # the validation split (None = seed)
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    train_projector: bool = True
    validation_split: float = 0.1  # used when the dataset has no validation split; carved out by image
    early_stopping_patience: int = 0  # evaluations without a lower eval loss (0 = off)
    target_metric: str = ""  # eval_loss | eval_perplexity
    target_op: str = "<="
    target_value: float = 0.0
    checkpoint_steps: int = 0  # 0 = checkpoint only when stopped
    save_total_limit: int | None = 2  # None = no rotation (a retention policy prunes instead)
    keep_checkpoints: bool = False  # keep checkpoints/ after a completed run
    resume_from: str | None = None  # an earlier output_dir: continue from its newest checkpoint
    sample_count: int = 3  # captions generated after training
    max_new_tokens: int = 32
    device: str = "auto"  # auto | cpu | cuda
    distributed: DistributedConfig = field(default_factory=DistributedConfig)  # ddp over several GPUs; not fsdp


class PairBatcher:
    """Turns pairs into model inputs: a chat of (image, prompt) answered by the caption, loss on the caption only."""

    def __init__(self, processor: Any, model: Any, prompt: str, max_length: int) -> None:
        self.processor, self.prompt, self.max_length = processor, prompt, max_length
        self.tokenizer = processor.tokenizer
        cfg = getattr(model.config, "image_token_id", None) or getattr(model.config, "image_token_index", None)
        self.image_token_id = cfg
        self.tokenizer.padding_side = "right"

    def _prompt_of(self, pair: Pair) -> str:
        """The row's own prompt (a multimodal example's text parts) or the run's."""
        return str(pair.extra.get(PROMPT_KEY) or self.prompt)

    def _caption(self, caption: str) -> str:
        ids = self.tokenizer(caption, add_special_tokens=False)["input_ids"][: self.max_length]
        return str(self.tokenizer.decode(ids))

    def _images(self, pairs: list[Pair]) -> list[Any]:
        from PIL import Image

        images = []
        for pair in pairs:
            with Image.open(pair.image) as img:
                images.append(img.convert("RGB"))
        return images

    def batch(self, pairs: list[Pair]) -> dict[str, torch.Tensor]:
        images = self._images(pairs)
        full = [
            self.processor.apply_chat_template(
                chat_messages(self._prompt_of(p), self._caption(p.caption)), add_generation_prompt=False
            )
            for p in pairs
        ]
        asked = [
            self.processor.apply_chat_template(chat_messages(self._prompt_of(p)), add_generation_prompt=True)
            for p in pairs
        ]
        inputs = self.processor(images=images, text=full, return_tensors="pt", padding=True)
        prompt_len = self.processor(images=images, text=asked, return_tensors="pt", padding=True)["attention_mask"].sum(
            1
        )
        labels = inputs["input_ids"].clone()
        for row, n in enumerate(prompt_len.tolist()):
            labels[row, :n] = -100
        labels[inputs["attention_mask"] == 0] = -100
        if self.image_token_id is not None:
            labels[inputs["input_ids"] == self.image_token_id] = -100
        inputs["labels"] = labels
        return dict(inputs)

    def generate(self, model: Any, pair: Pair, max_new_tokens: int, device: Any) -> str:
        return caption_images(model, self.processor, self._images([pair]), self._prompt_of(pair), max_new_tokens)[0]
