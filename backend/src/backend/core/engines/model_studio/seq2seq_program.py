"""Training program ``seq2seq``: an encoder-decoder graph that reads its sources and writes a target text (C2).

The graph's last input is the decoder ids, int64 ``[B, T]``; every input before it is a source: text (int64 ``[B, S]``),
a picture (float ``[B, C, H, W]``), a video (float ``[B, C, T, H, W]``) or numbers, read from a record field as the ``records`` program does. Its first output
is logits ``[B, T, V]``. With one source the field is ``source_field`` (default: the input's name, else ``source``); with
several, each reads the field with its own name or the one ``input_map`` gives it. The target text is in
``target_field`` (default ``target``). Texts are encoded with the ``tokenizer_path`` tokenizer or UTF-8 bytes. Teacher forcing: the decoder sees the target
shifted right behind a start token (the padding id, as T5 does) and is scored against the target followed by end of
text; padding is not scored. ``S`` and ``T`` are the text inputs' lengths (their value, a symbol's ``max``, else its
example). Validation reports ``loss``, ``perplexity`` and ``token_accuracy`` (teacher-forced) and, decoding greedily,
``bleu`` (corpus BLEU-4) and ``exact_match`` on up to 256 pairs (``ml/evaluation/seq2seq.py``). Encoding and decoding are
``graph_runtime.source_arrays``, ``target_arrays`` and ``greedy_decode``, so evaluation and the server do exactly the same.

Program ``ctc`` (``CtcProgram``) trains a graph without a decoder on the same records, such as speech recognition: its
one output is logits ``[B, moments, V]``, whose last id is the blank. A source that is a WAV file adds the word and
character error rate (``wer``, ``cer``) to the scores.
"""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from torch import nn

from backend.core.engines.ml.evaluation.seq2seq import ctc_loss, score_pairs
from backend.core.engines.ml.modalities.data import DataError, split_indices, split_seed
from backend.core.engines.ml.modalities.text.codec import CodecError, TokenCodec, load_codec, save_codec
from backend.core.engines.ml.modalities.text.windows import token_scores
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.runtime.graph_runtime import SEQ2SEQ_KIND, GraphInputError, first_output
from backend.core.engines.ml.runtime.records import CorpusError, image_opener, load_records
from backend.core.engines.ml.training.programs import ProgramContext, ProgramSetup
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.records_program import describe_inputs, parse_input_map
from backend.core.engines.model_studio.shapes import FLOATING, INTEGRAL
from backend.core.engines.model_studio.trainer import build_module
from backend.core.engines.model_studio.validator import GRAPH_IN, SUBGRAPH_CATEGORY, Analysis, analyze

TOKEN_RANK, LOGITS_RANK, MIN_INPUTS = 2, 3, 2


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
    """The sources, the decoder input's length and the vocabulary of an encoder-decoder graph, or a clear error."""
    d = a.definition
    assert d is not None
    if len(d.inputs) < MIN_INPUTS or not d.outputs:
        raise Seq2SeqError("A seq2seq graph needs one source input or more, then decoder ids [B, T], and logits first")
    *sources, decoder = [i.name for i in d.inputs]
    t = a.types[(GRAPH_IN, decoder)]
    if t.dtype not in INTEGRAL or t.rank != TOKEN_RANK:
        raise Seq2SeqError(
            f"The last input '{decoder}' must be the decoder's int64 token ids [B, T]; it is {t.dtype} of rank {t.rank}"
        )
    logits = a.types[a.output_sources[d.outputs[0].name].key]
    vocab = int(logits.shape[-1]) if logits.rank == LOGITS_RANK and logits.shape[-1].is_number else None
    if logits.dtype not in FLOATING or vocab is None:
        raise Seq2SeqError(f"The first output '{d.outputs[0].name}' must be logits [B, T, V] with a fixed V")
    for extra in d.outputs[1:]:
        if a.types[a.output_sources[extra.name].key].rank != 0:
            raise Seq2SeqError(f"Output '{extra.name}' must be a scalar loss (it is added to the loss)")
    target_length, fixed = _length(a, decoder)
    return {
        "sources": sources,
        "target_input": decoder,
        "output_name": d.outputs[0].name,
        "target_length": target_length,
        "fixed_target_length": fixed,
        "vocab_size": vocab,
        "encoder_modules": encoder_modules(a, sources),
    }


def encoder_modules(a: Analysis, sources: list[str]) -> list[str]:
    """The layers (``self.<node id>``) whose inputs come from the sources alone: decoding runs them once."""
    depends: dict[str, set[str]] = {}
    for node in a.order:
        found: set[str] = set()
        for src in a.inputs_of.get(node.id, {}).values():
            found |= {src.port} if src.node == GRAPH_IN else depends.get(src.node, {"?"})
        depends[node.id] = found
    return [
        n.id
        for n in a.order
        if depends[n.id] and depends[n.id] <= set(sources)
        and (a.components[n.id].member is not None or a.components[n.id].category == SUBGRAPH_CATEGORY)
    ]


def check_ctc_graph(a: Analysis) -> dict[str, Any]:
    """The sources, the moments and the vocabulary of a graph that guesses a token for every moment, or a clear error."""
    d = a.definition
    assert d is not None
    if not d.inputs or len(d.outputs) != 1:
        raise Seq2SeqError("A CTC graph needs one source input or more and one output, logits [B, moments, V]")
    logits = a.types[a.output_sources[d.outputs[0].name].key]
    moments, vocab = (a.env.concrete(v) for v in logits.shape[1:]) if logits.rank == LOGITS_RANK else (None, None)
    if logits.dtype not in FLOATING or moments is None or vocab is None:
        raise Seq2SeqError(f"The output '{d.outputs[0].name}' must be logits [B, moments, V] with a fixed V")
    return {
        "sources": [i.name for i in d.inputs],
        "target_input": "",
        "output_name": d.outputs[0].name,
        "target_length": int(moments),
        "fixed_target_length": True,
        "vocab_size": int(vocab),
        "encoder_modules": [],
        "decoding": graph_runtime.CTC,
        "blank_id": int(vocab) - 1,
    }


class Seq2SeqProgram:
    aux_weight = 0.01
    extra_ids = 0  # of the output, besides the tokenizer's
    check = staticmethod(check_seq2seq_graph)

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        o, p = ctx.params.options, ctx.params
        a = analyze(ModelPackage.model_validate(p.package))
        if a.errors or a.definition is None:
            first = a.errors[0].message if a.errors else "it is missing"
            raise Seq2SeqError(f"The graph has {len(a.errors)} error(s), first: {first}; fix them in Model Studio")
        self.spec = self.check(a)
        sources: list[str] = self.spec.pop("sources")
        self.target_field = str(o.get("target_field") or "target")
        self.aux_weight = float(o.get("aux_weight", self.aux_weight))
        try:
            self.codec: TokenCodec = load_codec(str(o.get("tokenizer_path") or ""))
            records = load_records(p.dataset_path)
        except (CodecError, CorpusError, OSError) as exc:
            raise Seq2SeqError(str(exc)) from exc
        fields = parse_input_map(o.get("input_map"))
        if len(sources) == 1:
            fields.setdefault(sources[0], str(o.get("source_field") or self._field(sources[0], records)))
        needed = [*(fields.get(name, name) for name in sources), self.target_field]
        records = [r for r in records if all(r.get(name) is not None for name in needed)]
        if not records:
            wanted = " and ".join(f"'{name}'" for name in needed)
            raise Seq2SeqError(f"No records with {wanted} in {p.dataset_path}")
        if (needs := self.codec.vocab_size + self.extra_ids) > self.spec["vocab_size"]:
            blank = " and the blank" if self.extra_ids else ""
            raise Seq2SeqError(
                f"The tokenizer has {self.codec.vocab_size} tokens but the logits have {self.spec['vocab_size']}; "
                f"set the output size (and the embeddings) to at least {needs}, for the tokens{blank}"
            )
        pad = self.codec.pad_id if self.codec.pad_id is not None else self.codec.eos_id
        if pad is None or self.codec.eos_id is None:
            raise Seq2SeqError("The tokenizer needs an end-of-text and a padding token")
        self.spec.update(start_id=pad, eos_id=self.codec.eos_id, pad_id=pad)
        try:
            self.spec["inputs"] = describe_inputs(a, fields, records[0], self.codec, skip=(self.spec["target_input"],))
            for entry in self.spec["inputs"]:
                if entry["encoding"] == graph_runtime.TEXT:
                    entry["pad_id"] = pad
            inputs = graph_runtime.source_arrays(self.codec, records, self.spec, image_opener(p.dataset_path))
        except (DataError, GraphInputError, CorpusError) as exc:
            raise Seq2SeqError(str(exc)) from exc
        targets = [str(r[self.target_field]) for r in records]
        self._check_targets(targets)
        self.rows = len(records)
        val_idx, train_idx = split_indices(self.rows, p.validation_split, split_seed(p.data_seed, p.seed), None)
        self.val_targets = [targets[int(i)] for i in val_idx]
        tensors = [torch.from_numpy(x) for x in (*inputs, *graph_runtime.target_arrays(self.codec, targets, self.spec))]
        module, self.source = build_module(a)
        train = torch.utils.data.TensorDataset(*[t[train_idx] for t in tensors])
        val = torch.utils.data.TensorDataset(*[t[val_idx] for t in tensors]) if len(val_idx) else None
        return ProgramSetup(module.build_model(), train, val)

    def _check_targets(self, targets: list[str]) -> None:
        """Longer targets are cut to the decoder's length."""

    @staticmethod
    def _field(source: str, records: list[dict[str, Any]]) -> str:
        """The field a single source reads when nothing names one."""
        return source if records and source in records[0] else "source"

    def step(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> tuple[torch.Tensor, dict[str, float]]:
        *inputs, labels = (t.to(ctx.device) for t in batch)
        out = model(*inputs)
        total, count, correct = token_scores(first_output(out), labels)
        loss = total / max(count, 1)
        if isinstance(out, tuple):
            loss = loss + self.aux_weight * sum(out[1:], torch.zeros((), device=loss.device))
        return loss, {"token_accuracy": correct / max(count, 1)}

    def evaluate(self, model: nn.Module, val_set: Any, ctx: ProgramContext) -> dict[str, float]:
        *sources, dec, labels = val_set.tensors
        return score_pairs(model, sources, dec, labels, self.val_targets, self.codec, self.spec, ctx.device)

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
            "target_field": self.target_field,
            "tokenizer": tokenizer,
        }
        (out_dir / graph_runtime.SPEC_FILE).write_text(json.dumps(spec, indent=2))
        return {
            "data_kind": SEQ2SEQ_KIND,
            "tokenizer": tokenizer,
            "target_length": self.spec["target_length"],
            "dataset_path": str(Path(ctx.params.dataset_path).resolve()),
            "dataset_rows": self.rows,
            "validation_split": ctx.params.validation_split,
        }


class CtcProgram(Seq2SeqProgram):
    """A graph without a decoder: for every moment of its source it guesses a token or a blank, and the loss counts
    every way to spread the target over the moments (Graves et al., 2006). Repeats are joined and blanks left out."""

    extra_ids = 1
    check = staticmethod(check_ctc_graph)

    def _check_targets(self, targets: list[str]) -> None:
        for text in targets:
            ids = self.codec.encode(text)
            need = len(ids) + sum(a == b for a, b in pairwise(ids))  # a blank must part two equal tokens
            if need > self.spec["target_length"]:
                raise Seq2SeqError(
                    f"'{text[:40]}' needs {need} moments but the graph has {self.spec['target_length']}; use a smaller "
                    "stride, longer recordings or a tokenizer with longer tokens"
                )

    def step(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> tuple[torch.Tensor, dict[str, float]]:
        *sources, _, labels = (t.to(ctx.device) for t in batch)
        total = ctc_loss(first_output(model(*sources)), labels, self.spec["blank_id"])
        return total / max(1, int((labels != graph_runtime.IGNORE_LABEL).sum())), {}
