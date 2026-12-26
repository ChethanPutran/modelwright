"""Training program ``seq2seq``: an encoder-decoder graph on (source, target) text pairs (C2).

The graph takes two int64 inputs, the source ids ``[B, S]`` and the decoder ids ``[B, T]`` (in that order), and its
first output is logits ``[B, T, V]``. Records hold ``source_field`` and ``target_field`` (default ``source`` and
``target``), encoded with the ``tokenizer_path`` tokenizer or UTF-8 bytes. Teacher forcing: the decoder sees the target
shifted right behind a start token (the padding id, as T5 does) and is scored against the target followed by end of
text; padding is not scored. ``S`` and ``T`` are the inputs' lengths (their value, a symbol's ``max``, else its
example). Validation reports ``loss``, ``perplexity`` and ``token_accuracy`` (teacher-forced) and, decoding greedily,
``bleu`` (corpus BLEU-4) and ``exact_match`` on up to ``MAX_DECODED`` pairs. Encoding and decoding are
``graph_runtime.seq2seq_arrays`` and ``greedy_decode``, so evaluation and the server do exactly the same.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from torch import nn

from backend.core.engines.ml.evaluation.captioning import bleu
from backend.core.engines.ml.modalities.data import DataError, split_indices, split_seed
from backend.core.engines.ml.modalities.text.codec import CodecError, TokenCodec, load_codec, save_codec
from backend.core.engines.ml.modalities.text.windows import MAX_LOG_LOSS, token_scores
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.runtime.graph_runtime import SEQ2SEQ_KIND, first_output
from backend.core.engines.ml.runtime.records import CorpusError, load_records
from backend.core.engines.ml.training.programs import ProgramContext, ProgramSetup
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.shapes import FLOATING, INTEGRAL
from backend.core.engines.model_studio.trainer import build_module
from backend.core.engines.model_studio.validator import GRAPH_IN, Analysis, analyze

TOKEN_RANK, LOGITS_RANK, INPUTS = 2, 3, 2
MAX_DECODED = 256  # validation pairs decoded for BLEU and exact match
EVAL_BATCH = 64


class Seq2SeqError(DataError):
    """The graph, the pairs or the tokenizer do not fit the seq2seq program."""


def _length(a: Analysis, name: str) -> tuple[int, bool]:
    """An input's length and whether it is fixed."""
    steps = a.types[(GRAPH_IN, name)].shape[1]
    if steps.is_number:
        return int(steps), True
    length = a.env.upper_bound(steps)
    if length is None:
        length = a.env.concrete(steps)
    if length is None:
        raise Seq2SeqError(f"Give input '{name}''s length a value, a max or an example")
    return int(length), False


def check_seq2seq_graph(a: Analysis) -> dict[str, Any]:
    """Input names, lengths and vocabulary of an encoder-decoder graph, or a clear error."""
    d = a.definition
    assert d is not None
    if len(d.inputs) != INPUTS or not d.outputs:
        raise Seq2SeqError("A seq2seq graph needs two inputs (source ids [B, S], decoder ids [B, T]) and logits first")
    for i in d.inputs:
        t = a.types[(GRAPH_IN, i.name)]
        if t.dtype not in INTEGRAL or t.rank != TOKEN_RANK:
            raise Seq2SeqError(
                f"Input '{i.name}' must be int64 token ids [B, length]; it is {t.dtype} of rank {t.rank}"
            )
    logits = a.types[a.output_sources[d.outputs[0].name].key]
    vocab = int(logits.shape[-1]) if logits.rank == LOGITS_RANK and logits.shape[-1].is_number else None
    if logits.dtype not in FLOATING or vocab is None:
        raise Seq2SeqError(f"The first output '{d.outputs[0].name}' must be logits [B, T, V] with a fixed V")
    for extra in d.outputs[1:]:
        if a.types[a.output_sources[extra.name].key].rank != 0:
            raise Seq2SeqError(f"Output '{extra.name}' must be a scalar loss (it is added to the loss)")
    source_length, _ = _length(a, d.inputs[0].name)
    target_length, fixed = _length(a, d.inputs[1].name)
    return {
        "source_input": d.inputs[0].name,
        "target_input": d.inputs[1].name,
        "output_name": d.outputs[0].name,
        "source_length": source_length,
        "target_length": target_length,
        "fixed_target_length": fixed,
        "vocab_size": vocab,
    }


class Seq2SeqProgram:
    aux_weight = 0.01

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        o, p = ctx.params.options, ctx.params
        a = analyze(ModelPackage.model_validate(p.package))
        if a.errors or a.definition is None:
            first = a.errors[0].message if a.errors else "it is missing"
            raise Seq2SeqError(f"The graph has {len(a.errors)} error(s), first: {first}; fix them in Model Studio")
        self.spec = check_seq2seq_graph(a)
        self.source_field = str(o.get("source_field") or "source")
        self.target_field = str(o.get("target_field") or "target")
        self.aux_weight = float(o.get("aux_weight", self.aux_weight))
        try:
            self.codec: TokenCodec = load_codec(str(o.get("tokenizer_path") or ""))
            records = load_records(p.dataset_path)
        except (CodecError, CorpusError, OSError) as exc:
            raise Seq2SeqError(str(exc)) from exc
        pairs = [
            (str(r[self.source_field]), str(r[self.target_field]))
            for r in records
            if r.get(self.source_field) is not None and r.get(self.target_field) is not None
        ]
        if not pairs:
            raise Seq2SeqError(f"No records with '{self.source_field}' and '{self.target_field}' in {p.dataset_path}")
        if self.codec.vocab_size > self.spec["vocab_size"]:
            raise Seq2SeqError(
                f"The tokenizer has {self.codec.vocab_size} tokens but the logits have {self.spec['vocab_size']}; "
                f"set the output size (and the embeddings) to at least {self.codec.vocab_size}"
            )
        pad = self.codec.pad_id if self.codec.pad_id is not None else self.codec.eos_id
        if pad is None or self.codec.eos_id is None:
            raise Seq2SeqError("The tokenizer needs an end-of-text and a padding token")
        self.spec.update(start_id=pad, eos_id=self.codec.eos_id, pad_id=pad)
        sources, targets = [s for s, _ in pairs], [t for _, t in pairs]
        src, dec, labels = graph_runtime.seq2seq_arrays(self.codec, sources, targets, self.spec)
        assert dec is not None and labels is not None
        self.rows = len(pairs)
        val_idx, train_idx = split_indices(len(pairs), p.validation_split, split_seed(p.data_seed, p.seed), None)
        self.val_targets = [targets[int(i)] for i in val_idx]
        tensors = [torch.from_numpy(x) for x in (src, dec, labels)]
        module, self.source = build_module(a)
        train = torch.utils.data.TensorDataset(*[t[train_idx] for t in tensors])
        val = torch.utils.data.TensorDataset(*[t[val_idx] for t in tensors]) if len(val_idx) else None
        return ProgramSetup(module.build_model(), train, val)

    def step(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> tuple[torch.Tensor, dict[str, float]]:
        src, dec, labels = (t.to(ctx.device) for t in batch)
        out = model(src, dec)
        total, count, correct = token_scores(first_output(out), labels)
        loss = total / max(count, 1)
        if isinstance(out, tuple):
            loss = loss + self.aux_weight * sum(out[1:], torch.zeros((), device=loss.device))
        return loss, {"token_accuracy": correct / max(count, 1)}

    def evaluate(self, model: nn.Module, val_set: Any, ctx: ProgramContext) -> dict[str, float]:
        src, dec, labels = val_set.tensors
        return score_pairs(model, src, dec, labels, self.val_targets, self.codec, self.spec, ctx.device)

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None

    def save(
        self, out_dir: Path, model: nn.Module, weights: dict[str, torch.Tensor], ctx: ProgramContext
    ) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in weights.items()}, str(out_dir / graph_runtime.WEIGHTS_FILE))
        (out_dir / graph_runtime.MODEL_FILE).write_text(self.source)
        package = ModelPackage.model_validate(ctx.params.package)
        (out_dir / "graph.json").write_text(json.dumps(package.model_dump(mode="json"), indent=2))
        tokenizer = save_codec(self.codec, out_dir)
        spec = {
            "kind": SEQ2SEQ_KIND,
            "task": "seq2seq",
            **self.spec,
            "source_field": self.source_field,
            "target_field": self.target_field,
            "tokenizer": tokenizer,
        }
        (out_dir / graph_runtime.SPEC_FILE).write_text(json.dumps(spec, indent=2))
        return {
            "data_kind": SEQ2SEQ_KIND,
            "tokenizer": tokenizer,
            "source_length": self.spec["source_length"],
            "target_length": self.spec["target_length"],
            "dataset_path": str(Path(ctx.params.dataset_path).resolve()),
            "dataset_rows": self.rows,
            "validation_split": ctx.params.validation_split,
        }


def score_pairs(
    model: Any,
    src: torch.Tensor,
    dec: torch.Tensor,
    labels: torch.Tensor,
    targets: list[str],
    codec: Any,
    spec: dict[str, Any],
    device: Any,
) -> dict[str, float]:
    """Teacher-forced loss, perplexity and token accuracy, then greedy BLEU and exact match (up to MAX_DECODED)."""
    total, count, correct = 0.0, 0, 0
    hypotheses: list[str] = []
    with torch.no_grad():
        for start in range(0, len(src), EVAL_BATCH):
            s, d, y = (t[start : start + EVAL_BATCH].to(device) for t in (src, dec, labels))
            t_sum, t_count, t_correct = token_scores(first_output(model(s, d)), y)
            total, count, correct = total + float(t_sum), count + t_count, correct + t_correct
            if len(hypotheses) < MAX_DECODED:
                hypotheses += [codec.decode(ids) for ids in graph_runtime.greedy_decode(model, s, spec)]
    hypotheses = hypotheses[:MAX_DECODED]
    references = targets[: len(hypotheses)]
    loss = total / max(count, 1)
    return {
        "loss": loss,
        "perplexity": math.exp(min(loss, MAX_LOG_LOSS)),
        "token_accuracy": correct / max(count, 1),
        "bleu": bleu([[r] for r in references], hypotheses) if hypotheses else 0.0,
        "exact_match": sum(h.strip() == r.strip() for h, r in zip(hypotheses, references, strict=True))
        / max(len(hypotheses), 1),
    }
