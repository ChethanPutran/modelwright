"""Language-model training programs for Model Studio graphs (loop programs of ml/training/programs.py).

**language_modeling**: next-token prediction. The graph has one input of int64 token ids ``[B, T]`` and its first output
is logits ``[B, T, V]``; position t is scored against token t + 1 (the shift). **masked_language_modeling**: BERT-style;
15 % of the non-special tokens are picked, 80 % of those become the mask token, 10 % a random token and 10 % stay, and
only the picked positions are scored. Any further graph outputs must be scalars, such as a mixture of experts'
``aux_loss``; they are added to the loss times ``aux_weight`` (default 0.01).

Data is a text corpus (JSONL/CSV/text records, a preprocessing output). Its texts are encoded with the tokenizer named by
the ``tokenizer_path`` option (the tokenization stage's output) or, without one, as UTF-8 bytes, joined with an
end-of-text token, and cut into windows of ``block_size`` tokens (plus one for the shift). ``block_size`` defaults to the
input's ``T`` (its value, or the declared ``max`` of a symbol). The model folder keeps the tokenizer, so evaluation and
serving encode text the same way. Metrics: ``loss``, ``perplexity`` and ``token_accuracy``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from torch import nn

from backend.core.engines.ml.modalities.data import DataError, split_seed
from backend.core.engines.ml.modalities.text.codec import CodecError, TokenCodec, load_codec, save_codec
from backend.core.engines.ml.modalities.text.corpus import load_texts
from backend.core.engines.ml.runtime.records import CorpusError
from backend.core.engines.ml.training.programs import ProgramContext, ProgramSetup
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.shapes import FLOATING, INTEGRAL
from backend.core.engines.model_studio.trainer import build_module
from backend.core.engines.model_studio.validator import GRAPH_IN, Analysis, analyze

EVAL_BATCH = 64
IGNORE = -100  # cross-entropy's ignore_index: positions that are not scored
MASK_RATE, MASK_TOKEN_SHARE, RANDOM_TOKEN_SHARE = 0.15, 0.8, 0.1
DEFAULT_AUX_WEIGHT = 0.01  # Switch Transformer's weight for the load-balancing loss
MAX_LOG_LOSS = 50.0  # perplexity is exp(loss); capped so a diverged model does not overflow
TOKEN_RANK, LOGITS_RANK = 2, 3


class LanguageModelError(DataError):
    """The graph, data or tokenizer does not fit a language-model program."""


def _analysis(ctx: ProgramContext) -> Analysis:
    a = analyze(ModelPackage.model_validate(ctx.params.package))
    if a.errors or a.definition is None:
        first = a.errors[0].message if a.errors else "it is missing"
        raise LanguageModelError(f"The graph has {len(a.errors)} error(s), first: {first}; fix them in Model Studio")
    return a


def check_token_graph(a: Analysis, block_option: int | None) -> tuple[str, str, int, int]:
    """Input name, logits output name, block size and vocabulary size of a token graph, or a clear error."""
    d = a.definition
    assert d is not None
    if len(d.inputs) != 1 or not d.outputs:
        raise LanguageModelError(
            "A language model graph needs one input (token ids [B, T]) and logits as its first output"
        )
    inp, out = d.inputs[0].name, d.outputs[0].name
    in_type = a.types[(GRAPH_IN, inp)]
    if in_type.dtype not in INTEGRAL or in_type.rank != TOKEN_RANK:
        raise LanguageModelError(
            f"Graph input '{inp}' must be int64 token ids [B, T]; it is {in_type.dtype} of rank {in_type.rank}"
        )
    logits = a.types[a.output_sources[out].key]
    vocab = int(logits.shape[-1]) if logits.rank == LOGITS_RANK and logits.shape[-1].is_number else None
    if logits.dtype not in FLOATING or vocab is None:
        raise LanguageModelError(f"The first output '{out}' must be logits [B, T, V] with a fixed vocabulary size V")
    for extra in d.outputs[1:]:
        t = a.types[a.output_sources[extra.name].key]
        if t.rank != 0 or t.dtype not in FLOATING:
            raise LanguageModelError(f"Output '{extra.name}' must be a scalar loss (it is added to the loss)")
    steps = in_type.shape[1]
    fixed = int(steps) if steps.is_number else None
    longest = a.env.upper_bound(steps)
    if block_option:
        if fixed is not None and fixed != block_option:
            raise LanguageModelError(f"block_size is {block_option} but the graph input takes exactly {fixed} tokens")
        if longest is not None and block_option > longest:
            raise LanguageModelError(f"block_size is {block_option} but the input's T allows at most {longest}")
        block = block_option
    elif longest is not None:
        block = longest
    else:
        raise LanguageModelError("Set block_size, or give the input's T a value or a max (the longest window)")
    return inp, out, block, vocab


def token_windows(codec: TokenCodec, texts: list[str], length: int) -> torch.Tensor:
    """The corpus as one stream (texts joined by end-of-text) cut into non-overlapping windows of ``length`` ids."""
    stream: list[int] = []
    for text in texts:
        stream.extend(codec.encode(text))
        if codec.eos_id is not None:
            stream.append(codec.eos_id)
    count = len(stream) // length
    if count == 0:
        raise LanguageModelError(f"The corpus has {len(stream)} tokens, fewer than one window of {length}")
    return torch.tensor(stream[: count * length], dtype=torch.long).view(count, length)


class _TokenProgram:
    """What both programs share: graph and data checks, windows, the loss over logits and the saved model folder."""

    kind = ""
    shift = 0  # 1 for next-token prediction: windows hold one extra token

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        o = ctx.params.options
        a = _analysis(ctx)
        block_option = int(o["block_size"]) if o.get("block_size") else None
        self.input_name, self.output_name, self.block_size, self.vocab = check_token_graph(a, block_option)
        try:
            self.codec = load_codec(str(o.get("tokenizer_path") or ""))
            texts = load_texts(ctx.params.dataset_path, field=o.get("text_field") or None)
        except (CodecError, CorpusError) as exc:
            raise LanguageModelError(str(exc)) from exc
        if self.codec.vocab_size > self.vocab:
            raise LanguageModelError(
                f"The tokenizer has {self.codec.vocab_size} tokens but the logits have {self.vocab}; "
                f"set the output size (and the embedding) to at least {self.codec.vocab_size}"
            )
        self.check_codec()
        self.aux_weight = float(o.get("aux_weight", DEFAULT_AUX_WEIGHT))
        self.tokenizer_source = str(o.get("tokenizer_path") or "")
        windows = token_windows(self.codec, texts, self.block_size + self.shift)
        order = torch.randperm(len(windows), generator=torch.Generator().manual_seed(self._split_seed(ctx)))
        n_val = int(len(windows) * ctx.params.validation_split)
        if n_val == 0 and ctx.params.validation_split > 0 and len(windows) > 1:
            n_val = 1
        self.windows = len(windows)
        module, self.source = build_module(a)
        train = torch.utils.data.TensorDataset(windows[order[n_val:]])
        val = torch.utils.data.TensorDataset(windows[order[:n_val]]) if n_val else None
        return ProgramSetup(module.build_model(), train, val)

    @staticmethod
    def _split_seed(ctx: ProgramContext) -> int:
        return split_seed(ctx.params.data_seed, ctx.params.seed)

    def check_codec(self) -> None:
        return None

    def inputs_and_labels(self, window: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def _forward(self, model: nn.Module, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        out = model(inputs)
        if isinstance(out, tuple):
            return out[0], sum(out[1:], torch.zeros((), device=inputs.device))
        return out, None

    def _losses(
        self, model: nn.Module, window: torch.Tensor, generator: torch.Generator, ctx: ProgramContext
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Loss to optimise, token cross-entropy (summed), scored tokens and correct predictions."""
        inputs, labels = self.inputs_and_labels(window, generator)
        inputs, labels = inputs.to(ctx.device), labels.to(ctx.device)
        logits, aux = self._forward(model, inputs)
        flat = logits.reshape(-1, logits.shape[-1]).float()
        target = labels.reshape(-1)
        total = nn.functional.cross_entropy(flat, target, ignore_index=IGNORE, reduction="sum")
        scored = target != IGNORE
        count = int(scored.sum())
        correct = int((flat.argmax(-1)[scored] == target[scored]).sum())
        loss = total / max(count, 1)
        if aux is not None:
            loss = loss + self.aux_weight * aux
        return loss, total.detach(), count, correct

    def step(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> tuple[torch.Tensor, dict[str, float]]:
        (window,) = batch
        loss, _, count, correct = self._losses(model, window, self.generator, ctx)
        return loss, {"token_accuracy": correct / max(count, 1)}

    def evaluate(self, model: nn.Module, val_set: Any, ctx: ProgramContext) -> dict[str, float]:
        generator = torch.Generator().manual_seed(self._split_seed(ctx))  # the same masks at every evaluation
        total, tokens, correct = 0.0, 0, 0
        for start in range(0, len(val_set), EVAL_BATCH):
            (window,) = val_set[start : start + EVAL_BATCH]
            _, summed, count, right = self._losses(model, window, generator, ctx)
            total, tokens, correct = total + float(summed), tokens + count, correct + right
        loss = total / max(tokens, 1)
        return {
            "loss": loss,
            "perplexity": math.exp(min(loss, MAX_LOG_LOSS)),
            "token_accuracy": correct / max(tokens, 1),
        }

    generator: torch.Generator

    def state_dict(self) -> dict[str, Any]:
        return {"generator": self.generator.get_state()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "generator" in state:
            self.generator.set_state(state["generator"])

    def save(
        self, out_dir: Path, model: nn.Module, weights: dict[str, torch.Tensor], ctx: ProgramContext
    ) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in weights.items()}, str(out_dir / "weights.safetensors"))
        (out_dir / "model.py").write_text(self.source)
        package = ModelPackage.model_validate(ctx.params.package)
        (out_dir / "graph.json").write_text(json.dumps(package.model_dump(mode="json"), indent=2))
        tokenizer = save_codec(self.codec, out_dir)
        spec = {
            "kind": self.kind,
            "task": ctx.params.program,
            "input_name": self.input_name,
            "output_name": self.output_name,
            "block_size": self.block_size,
            "vocab_size": self.vocab,
            "tokenizer": tokenizer,
            "eos_id": self.codec.eos_id,
            "mask_id": self.codec.mask_id,
            "pad_id": self.codec.pad_id,
        }
        (out_dir / "spec.json").write_text(json.dumps(spec, indent=2))
        return {
            "tokenizer": tokenizer,
            "tokenizer_source": self.tokenizer_source or "bytes",
            "block_size": self.block_size,
            "windows": self.windows,
        }


class LanguageModelingProgram(_TokenProgram):
    kind = "language_model"
    shift = 1

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        self.generator = torch.Generator().manual_seed(ctx.params.seed)
        return super().setup(ctx)

    def inputs_and_labels(self, window: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        return window[:, :-1], window[:, 1:]


def mask_tokens(
    ids: torch.Tensor, codec: TokenCodec, generator: torch.Generator, rate: float = MASK_RATE
) -> tuple[torch.Tensor, torch.Tensor]:
    """BERT masking: inputs with picked tokens replaced (80 % mask, 10 % random, 10 % kept) and labels at those only.

    Special tokens are never picked; a batch with nothing picked gets one picked token, so the loss is defined."""
    assert codec.mask_id is not None
    special = torch.isin(ids, torch.tensor(codec.special_ids, dtype=ids.dtype))
    draw = torch.rand(ids.shape, generator=generator)
    picked = (draw < rate) & ~special
    if not picked.any() and (~special).any():
        picked.view(-1)[torch.where((~special).view(-1), draw.view(-1), 2.0).argmin()] = True
    roll = torch.rand(ids.shape, generator=generator)
    inputs = ids.clone()
    inputs[picked & (roll < MASK_TOKEN_SHARE)] = codec.mask_id
    swap = picked & (roll >= MASK_TOKEN_SHARE) & (roll < MASK_TOKEN_SHARE + RANDOM_TOKEN_SHARE)
    inputs[swap] = torch.randint(0, codec.vocab_size, ids.shape, generator=generator, dtype=ids.dtype)[swap]
    labels = torch.where(picked, ids, torch.full_like(ids, IGNORE))
    return inputs, labels


class MaskedLanguageModelingProgram(_TokenProgram):
    kind = "masked_language_model"

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        self.generator = torch.Generator().manual_seed(ctx.params.seed)
        self.rate = float(ctx.params.options.get("mask_rate", MASK_RATE))
        return super().setup(ctx)

    def check_codec(self) -> None:
        if self.codec.mask_id is None:
            raise LanguageModelError(
                "Masked language modeling needs a tokenizer with a mask token (WordPiece or bytes)"
            )

    def inputs_and_labels(self, window: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        return mask_tokens(window, self.codec, generator, self.rate)
