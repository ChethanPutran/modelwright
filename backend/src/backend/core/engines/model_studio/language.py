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
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from torch import nn

from backend.core.engines.ml.modalities.data import DataError, split_seed
from backend.core.engines.ml.modalities.text.codec import CodecError, load_codec, save_codec
from backend.core.engines.ml.modalities.text.corpus import load_texts
from backend.core.engines.ml.modalities.text.windows import (
    MASK_RATE,
    inputs_and_labels,
    score_windows,
    split_windows,
    token_scores,
    token_windows,
)
from backend.core.engines.ml.runtime.graph_runtime import first_output
from backend.core.engines.ml.runtime.records import CorpusError
from backend.core.engines.ml.training.programs import ProgramContext, ProgramSetup
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.shapes import FLOATING, INTEGRAL
from backend.core.engines.model_studio.trainer import build_module
from backend.core.engines.model_studio.validator import GRAPH_IN, Analysis, analyze

DEFAULT_AUX_WEIGHT = 0.01  # Switch Transformer's weight for the load-balancing loss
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


class _TokenProgram:
    """What both programs share: graph and data checks, windows, the loss over logits and the saved model folder."""

    kind = ""
    causal = False  # next-token prediction: windows hold one extra token for the shift

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        o = ctx.params.options
        self.generator = torch.Generator().manual_seed(ctx.params.seed)
        self.rate = float(o.get("mask_rate", MASK_RATE))
        a = _analysis(ctx)
        block_option = int(o["block_size"]) if o.get("block_size") else None
        self.input_name, self.output_name, self.block_size, self.vocab = check_token_graph(a, block_option)
        try:
            self.codec = load_codec(str(o.get("tokenizer_path") or ""))
            texts = load_texts(ctx.params.dataset_path, field=o.get("text_field") or None)
            windows = token_windows(self.codec, texts, self.block_size + int(self.causal)) if texts else None
        except (CodecError, CorpusError, DataError) as exc:
            raise LanguageModelError(str(exc)) from exc
        if windows is None:
            raise LanguageModelError(f"No texts found in {ctx.params.dataset_path}")
        if self.codec.vocab_size > self.vocab:
            raise LanguageModelError(
                f"The tokenizer has {self.codec.vocab_size} tokens but the logits have {self.vocab}; "
                f"set the output size (and the embedding) to at least {self.codec.vocab_size}"
            )
        if not self.causal and self.codec.mask_id is None:
            raise LanguageModelError("Masked language modeling needs a tokenizer with a mask token (WordPiece or bytes)")
        self.aux_weight = float(o.get("aux_weight", DEFAULT_AUX_WEIGHT))
        self.tokenizer_source = str(o.get("tokenizer_path") or "")
        train_idx, val_idx = split_windows(len(windows), ctx.params.validation_split, self._split_seed(ctx))
        self.windows = len(windows)
        module, self.source = build_module(a)
        train = torch.utils.data.TensorDataset(windows[train_idx])
        val = torch.utils.data.TensorDataset(windows[val_idx]) if len(val_idx) else None
        return ProgramSetup(module.build_model(), train, val)

    @staticmethod
    def _split_seed(ctx: ProgramContext) -> int:
        return split_seed(ctx.params.data_seed, ctx.params.seed)

    def step(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> tuple[torch.Tensor, dict[str, float]]:
        (window,) = batch
        inputs, labels = inputs_and_labels(window, self.causal, self.codec, self.generator, self.rate)
        out = model(inputs.to(ctx.device))
        total, count, correct = token_scores(first_output(out), labels.to(ctx.device))
        loss = total / max(count, 1)
        if isinstance(out, tuple):  # further outputs are scalar losses, such as an MoE's load balancing
            loss = loss + self.aux_weight * sum(out[1:], torch.zeros((), device=loss.device))
        return loss, {"token_accuracy": correct / max(count, 1)}

    def evaluate(self, model: nn.Module, val_set: Any, ctx: ProgramContext) -> dict[str, float]:
        scores = score_windows(
            model, val_set.tensors[0], self.causal, self.codec, self._split_seed(ctx), self.rate, ctx.device
        )
        scores.pop("evaluated_tokens")
        return scores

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
            "mask_rate": self.rate,
        }
        (out_dir / "spec.json").write_text(json.dumps(spec, indent=2))
        return {
            "tokenizer": tokenizer,
            "tokenizer_source": self.tokenizer_source or "bytes",
            "block_size": self.block_size,
            "windows": self.windows,
            # what evaluation needs to score the same held-out windows
            "dataset_path": str(Path(ctx.params.dataset_path).resolve()),
            "dataset_rows": self.windows,
            "validation_split": ctx.params.validation_split,
        }


class LanguageModelingProgram(_TokenProgram):
    kind = "language_model"
    causal = True


class MaskedLanguageModelingProgram(_TokenProgram):
    kind = "masked_language_model"
