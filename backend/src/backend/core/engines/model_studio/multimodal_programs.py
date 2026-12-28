"""Programs that write several kinds of tokens in one sequence: a caption and a picture, or a description, a clip and
its sound.

The option ``parts`` names the record fields, joined by ``+`` (``parts=caption+image``). A text field is spelled in bytes,
``text_length`` of them with the end of text and the padding. A field of files (pictures, clips, WAV) becomes tokens
through a trained tokenizer: ``autoencoder`` for the first such part, ``second_autoencoder`` for the second. All parts
share one vocabulary: the bytes, then the codes of each tokenizer, then a token that begins each part, then the hidden
token.

- ``multimodal_autoregressive``: a causal graph writes the parts one after another, as Chameleon does. With
  ``order=random`` the parts come in another order every batch, so one model writes any part from the others.
- ``multimodal_masked``: a graph that sees every token fills in the hidden ones, as 4M does. Half of the rows have a
  whole part hidden, so it learns to make any part from the others.

The graph takes ``tokens [B, T]`` and returns scores ``[B, T, V]`` for the shared vocabulary. Held-out records score how
well each part is made from each other one (with the fixed order, from those before it): ``<from>_to_<to>_exact`` for a text, ``_psnr`` for pictures and clips, ``_gap`` for sounds,
against what the tokenizer itself rebuilds. Texts written that way are kept in ``written.json``."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from backend.core.engines.ml.modalities.audio.modality import WAV_SUFFIX
from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.modalities.image.data import IMAGE_SUFFIXES
from backend.core.engines.ml.modalities.text.codec import load_codec
from backend.core.engines.ml.modalities.video.frames import VIDEO_SUFFIXES
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.runtime.graph_runtime import CLIP, IMAGE, SOUND, TEXT, GraphInputError
from backend.core.engines.ml.runtime.records import CorpusError, image_opener, load_records
from backend.core.engines.ml.training.programs import ProgramContext, ProgramSetup
from backend.core.engines.model_studio.conditions import PIXELS, psnr
from backend.core.engines.model_studio.generative import Sampling, _analysis, _concrete, _split, sample_spec
from backend.core.engines.model_studio.latent import FOLDER, TokenSpace
from backend.core.engines.model_studio.shapes import INTEGRAL
from backend.core.engines.model_studio.trainer import build_module
from backend.core.engines.model_studio.validator import GRAPH_IN

TEXT_LENGTH = 40  # bytes of a text, with the end of text
CHECKED = 32  # held-out records scored for every pair of parts
SHOWN_TEXTS = 8
MASK_STEPS = 12
WHOLE_PART = 0.5  # share of rows in which a masked model sees one whole part hidden
SEQUENCE_RANK = 2
MEDIA_SUFFIXES = {*IMAGE_SUFFIXES, *VIDEO_SUFFIXES, WAV_SUFFIX}
LAYOUT_FILE = "multimodal.json"
WRITTEN_FILE = "written.json"


@dataclass
class Part:
    """One field of the records and where its tokens lie in the shared vocabulary."""

    field: str
    length: int
    offset: int
    size: int
    encoding: str = TEXT
    space: TokenSpace | None = None


class Layout:
    """The parts in their order, and the ids of the tokens that are no part's own: a begin per part and the hidden one."""

    def __init__(self, parts: list[Part]) -> None:
        self.parts = parts
        first_free = max(p.offset + p.size for p in parts)
        self.begins = [first_free + i for i in range(len(parts))]
        self.hidden = first_free + len(parts)
        self.vocab = self.hidden + 1
        self.length = sum(p.length + 1 for p in parts)

    def sequence(self, rows: Sequence[torch.Tensor], order: Sequence[int]) -> torch.Tensor:
        """``[N, length]``: for each part in ``order``, its begin token and its tokens in the shared vocabulary."""
        pieces = []
        for i in order:
            pieces += [torch.full_like(rows[i][:, :1], self.begins[i]), rows[i] + self.parts[i].offset]
        return torch.cat(pieces, 1)

    def spans(self, order: Sequence[int]) -> dict[int, tuple[int, int]]:
        """Where the tokens of each part lie in a sequence of that order (its begin token is just before)."""
        out, at = {}, 0
        for i in order:
            out[i] = (at + 1, at + 1 + self.parts[i].length)
            at += self.parts[i].length + 1
        return out

    def describe(self) -> dict[str, Any]:
        parts = [
            {"field": p.field, "encoding": p.encoding, "length": p.length, "offset": p.offset, "size": p.size}
            for p in self.parts
        ]
        return {"parts": parts, "begins": self.begins, "hidden": self.hidden, "vocabulary": self.vocab}


def parse_parts(value: Any) -> list[str]:
    fields = [f.strip() for f in str(value or "").split("+") if f.strip()]
    if len(fields) < 2:  # noqa: PLR2004
        raise DataError("Name two record fields or more in the option parts, joined by +: parts=caption+image")
    if len(set(fields)) != len(fields):
        raise DataError(f"parts names a field twice: {'+'.join(fields)}")
    return fields


def _is_file(value: Any) -> bool:
    return isinstance(value, str) and Path(value).suffix.lower() in MEDIA_SUFFIXES


class _Multimodal(Sampling):
    """Records, the shared vocabulary, scores and files of both programs."""

    kind = ""
    layout: Layout
    eval_batch = 64

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        a, o = _analysis(ctx), ctx.params.options
        d = a.definition
        assert d is not None
        if [i.name for i in d.inputs] != ["tokens"] or len(d.outputs) != 1:
            raise DataError(
                "A multimodal token graph needs one input 'tokens' [B, T] and one output, the scores [B, T, V]"
            )
        self.x_name, self.order = "tokens", ["tokens"]
        fields = parse_parts(o.get("parts"))
        try:
            records = load_records(ctx.params.dataset_path)
        except (CorpusError, OSError) as exc:
            raise DataError(str(exc)) from exc
        if not records:
            raise DataError(f"No records found in {ctx.params.dataset_path}")
        parts, rows = self._read(fields, records, ctx)
        media = [p for p in parts if p.space is not None]
        if not media:
            raise DataError("One part or more must be files (pictures, clips or WAV files) for a tokenizer to read")
        self.layout = Layout(parts)
        self._check(a)
        self.records = records
        self.temperature = float(o.get("temperature", 1.0))
        self.shown_part = parts.index(media[0])
        assert media[0].space is not None
        spec = sample_spec(list(media[0].space.pixel_shape), media[0].encoding)
        spec.kind = f"{self.kind}_{spec.kind.replace('gan_', '')}"
        spec.input_name, spec.output_name = self.x_name, d.outputs[0].name
        self.spec, self.analysis, self.real = spec, a, np.empty((len(records), 0))
        module, self.source = build_module(a)
        self.noise = torch.Generator().manual_seed(ctx.params.seed + 7 + (ctx.dist.rank if ctx.dist else 0))
        self.draw = torch.Generator().manual_seed(ctx.params.seed)
        train, val = _split(rows[0].numpy(), ctx, *rows[1:])
        self.shown = val if val is not None else train
        return ProgramSetup(module.build_model(), train, val)

    def _read(
        self, fields: list[str], records: list[dict[str, Any]], ctx: ProgramContext
    ) -> tuple[list[Part], list[torch.Tensor]]:
        o = ctx.params.options
        codec = load_codec("")  # bytes
        assert codec.eos_id is not None and codec.pad_id is not None
        folders = [str(o.get("autoencoder") or ""), str(o.get("second_autoencoder") or "")]
        opener = image_opener(ctx.params.dataset_path)
        parts, rows, offset, used = [], [], codec.vocab_size, 0
        text_length = int(o.get("text_length", TEXT_LENGTH))
        for name in fields:
            values = [r.get(name) for r in records]
            if any(v is None for v in values):
                raise DataError(f"Record {values.index(None) + 1} has no field '{name}', which parts names")
            if not _is_file(values[0]):
                ids = np.full((len(values), text_length), codec.pad_id, dtype=np.int64)
                for i, value in enumerate(values):
                    spelled = [*codec.encode(str(value))[: text_length - 1], codec.eos_id]
                    ids[i, : len(spelled)] = spelled
                parts.append(Part(name, text_length, 0, codec.vocab_size))
                rows.append(torch.from_numpy(ids))
                continue
            if used == len(folders) or not folders[used]:
                which = "second_autoencoder" if used else "autoencoder"
                raise DataError(f"The part '{name}' holds files: it needs a trained tokenizer in {which}")
            space = TokenSpace(folders[used], ctx.device)
            shape = [int(v) for v in space.pixel_shape]
            suffix = Path(str(values[0])).suffix.lower()
            encoding = SOUND if suffix == WAV_SUFFIX else IMAGE if len(shape) == 3 else CLIP  # noqa: PLR2004
            entry = {"name": name, "field": name, "dtype": "float32", "shape": shape, "encoding": encoding}
            try:
                samples = graph_runtime.field_array(values, entry, None, opener)
            except (GraphInputError, CorpusError) as exc:
                raise DataError(str(exc)) from exc
            if encoding in PIXELS:
                samples = samples * 2.0 - 1.0
            tokens = space.encode(torch.from_numpy(samples))
            parts.append(Part(name, tokens.shape[1], offset, space.vocabulary, encoding, space))
            rows.append(tokens)
            offset, used = offset + space.vocabulary, used + 1
        return parts, rows

    def _check(self, a: Any) -> None:
        d = a.definition
        given = a.types[(GRAPH_IN, self.x_name)]
        if given.rank != SEQUENCE_RANK or given.dtype not in INTEGRAL:
            raise DataError(f"The input 'tokens' must be int64 [B, T]; it is {given.dtype} of rank {given.rank}")
        scores = _concrete(a, a.types[a.output_sources[d.outputs[0].name].key].shape)
        layout = self.layout
        if scores[-1] != layout.vocab:
            raise DataError(
                f"The graph scores {scores[-1]} tokens, but these parts need {layout.vocab}: the bytes, "
                f"{' and '.join(str(p.size) for p in layout.parts if p.space)} codes, a begin per part and the hidden "
                f"token. Set the embedding and the last layer to {layout.vocab}"
            )
        most = a.env.upper_bound(given.shape[1]) or a.env.concrete(given.shape[1])
        if most is not None and int(most) < layout.length:
            raise DataError(f"The graph reads at most {most} tokens, but the parts take {layout.length}")

    def _guess(self, scores: torch.Tensor, part: int) -> torch.Tensor:
        """A token of ``part`` for every row of scores ``[..., V]``, in the part's own ids."""
        p = self.layout.parts[part]
        own = scores[..., p.offset : p.offset + p.size] / max(self.temperature, 1e-3)
        chances = own.softmax(-1).float().cpu()
        picked = torch.multinomial(chances.flatten(0, -2), 1, generator=self.draw).reshape(chances.shape[:-1])
        return picked.to(scores.device)

    def _complete(self, model: nn.Module, rows: Sequence[torch.Tensor], given: list[int]) -> list[torch.Tensor]:
        """Every part, with those not in ``given`` made by the model (in each part's own ids)."""
        raise NotImplementedError

    def _taught(self, source: int, target: int) -> bool:
        """Whether the model learnt to make ``target`` from ``source``, so the pair is scored."""
        return True

    @torch.no_grad()
    def _made(self, model: nn.Module, n: int, ctx: ProgramContext, given: list[int]) -> list[torch.Tensor]:
        rows = [r[:n].to(ctx.device) for r in self.shown[:n]]
        self.draw = torch.Generator().manual_seed(ctx.params.seed)
        model.eval()
        return self._complete(model, rows, given)

    def _source(self) -> int:
        """The part that the pictures of a run are made from: the first text, else the first part that is not shown."""
        texts = [i for i, p in enumerate(self.layout.parts) if p.space is None]
        return texts[0] if texts else next(i for i in range(len(self.layout.parts)) if i != self.shown_part)

    def _sample(self, model: nn.Module, n: int, ctx: ProgramContext) -> torch.Tensor:
        made = self._made(model, n, ctx, [self._source()])[self.shown_part]
        space = self.layout.parts[self.shown_part].space
        assert space is not None
        return space.decode(made)

    def _pair_scores(self, model: nn.Module, ctx: ProgramContext, out_dir: Path) -> dict[str, float]:
        scores: dict[str, float] = {}
        written = []
        rows = [r.to(ctx.device) for r in self.shown[:CHECKED]]
        codec = load_codec("")
        for source, src in enumerate(self.layout.parts):
            made = self._made(model, CHECKED, ctx, [source])
            for target, part in enumerate(self.layout.parts):
                if target == source or not self._taught(source, target):
                    continue
                name = f"{src.field}_to_{part.field}"
                if part.space is None:
                    texts = [_spelled(codec, r) for r in made[target].tolist()]
                    wanted = [_spelled(codec, r) for r in rows[target].tolist()]
                    scores[f"{name}_exact"] = round(sum(map(str.__eq__, texts, wanted)) / max(1, len(wanted)), 4)
                    written += [
                        {"from": src.field, "to": part.field, "wanted": w, "written": t}
                        for w, t in zip(wanted[:SHOWN_TEXTS], texts[:SHOWN_TEXTS], strict=True)
                    ]
                    continue
                real, guess = part.space.decode(rows[target]).cpu(), part.space.decode(made[target]).cpu()
                if part.encoding == SOUND:  # spectrograms: how far apart on average
                    scores[f"{name}_gap"] = round(float((guess - real).abs().mean()), 4)
                else:
                    scores[f"{name}_psnr"] = psnr(guess, real)
        (out_dir / WRITTEN_FILE).write_text(json.dumps(written, indent=2), encoding="utf-8")
        return scores

    def save(
        self, out_dir: Path, model: nn.Module, weights: dict[str, torch.Tensor], ctx: ProgramContext
    ) -> dict[str, Any]:
        self._files(out_dir, weights, ctx)
        layout = self.layout.describe()
        media = [p for p in self.layout.parts if p.space is not None]
        for n, (part, entry) in enumerate(
            zip(media, [e for e in layout["parts"] if e["encoding"] != TEXT], strict=True)
        ):
            entry["tokenizer"] = FOLDER if n == 0 else f"{FOLDER}_{n + 1}"
            assert part.space is not None
            part.space.save(out_dir, entry["tokenizer"])
            entry["grid"] = part.space.grid
        (out_dir / LAYOUT_FILE).write_text(json.dumps(layout, indent=2), encoding="utf-8")
        result = {
            **self._record(ctx),
            "vocabulary": self.layout.vocab,
            "sequence_length": self.layout.length,
            "parts": [p.field for p in self.layout.parts],
        }
        if self._can_sample(ctx):
            result |= self._pair_scores(model, ctx, out_dir)
        return result


def _spelled(codec: Any, ids: list[int]) -> str:
    """The text of byte ids up to the end of text."""
    end = ids.index(codec.eos_id) if codec.eos_id in ids else len(ids)
    return str(codec.decode([i for i in ids[:end] if i != codec.pad_id]))


class MultimodalAutoregressiveProgram(_Multimodal):
    kind = "multimodal_autoregressive"

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        self.shuffled = str(ctx.params.options.get("order", "fixed")) == "random"
        return super().setup(ctx)

    def _taught(self, source: int, target: int) -> bool:
        return self.shuffled or source < target  # in the fixed order a part is only written after those before it

    def _order(self) -> list[int]:
        count = len(self.layout.parts)
        return torch.randperm(count, generator=self.noise).tolist() if self.shuffled else list(range(count))

    def _loss(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> torch.Tensor:
        seq = self.layout.sequence([r.to(ctx.device) for r in batch], self._order())
        scores: torch.Tensor = model(seq)
        return nn.functional.cross_entropy(scores[:, :-1].flatten(0, 1), seq[:, 1:].flatten())

    def _complete(self, model: nn.Module, rows: Sequence[torch.Tensor], given: list[int]) -> list[torch.Tensor]:
        layout = self.layout
        order = [*given, *(i for i in range(len(layout.parts)) if i not in given)]
        seq = layout.sequence(rows, given)
        out = list(rows)
        for i in order[len(given) :]:
            seq = torch.cat([seq, torch.full_like(seq[:, :1], layout.begins[i])], 1)
            made = []
            for _ in range(layout.parts[i].length):
                token = self._guess(model(seq)[:, -1], i)
                made.append(token)
                seq = torch.cat([seq, (token + layout.parts[i].offset)[:, None]], 1)
            out[i] = torch.stack(made, 1)
        return out


class MultimodalMaskedProgram(_Multimodal):
    kind = "multimodal_masked"

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        self.steps = max(1, int(ctx.params.options.get("steps", MASK_STEPS)))
        setup = super().setup(ctx)
        order = list(range(len(self.layout.parts)))
        self.spans = self.layout.spans(order)
        self.part_of = torch.full((self.layout.length,), -1, dtype=torch.long)
        for i, (start, end) in self.spans.items():
            self.part_of[start:end] = i
        return setup

    def _loss(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> torch.Tensor:
        rows = list(batch)
        n, length = len(rows[0]), self.layout.length
        seq = self.layout.sequence(rows, range(len(rows)))
        own = self.part_of >= 0
        share = torch.cos(torch.rand(n, 1, generator=self.noise) * math.pi / 2)
        hidden = (torch.rand(n, length, generator=self.noise) < share) & own
        whole = torch.rand(n, generator=self.noise) < WHOLE_PART
        picked = torch.randint(0, len(rows), (n,), generator=self.noise)
        hidden |= whole[:, None] & (self.part_of[None] == picked[:, None])
        empty = ~hidden.any(1)  # every row hides one token at least
        places = own.nonzero().flatten()
        one = places[torch.randint(0, len(places), (n,), generator=self.noise)]
        hidden[empty, one[empty]] = True
        seq, hidden = seq.to(ctx.device), hidden.to(ctx.device)
        scores: torch.Tensor = model(seq.masked_fill(hidden, self.layout.hidden))
        return nn.functional.cross_entropy(scores[hidden], seq[hidden])

    def _complete(self, model: nn.Module, rows: Sequence[torch.Tensor], given: list[int]) -> list[torch.Tensor]:
        layout = self.layout
        filled = [r if i in given else torch.zeros_like(r) for i, r in enumerate(rows)]
        seq = layout.sequence(filled, range(len(rows)))
        targets = [i for i in range(len(rows)) if i not in given]
        hidden = torch.zeros_like(seq, dtype=torch.bool)
        for i in targets:
            hidden[:, slice(*self.spans[i])] = True
        seq = seq.masked_fill(hidden, layout.hidden)
        free = int(hidden[0].sum())
        for step in range(1, self.steps + 1):
            still = seq == layout.hidden
            scores = model(seq)
            guess = torch.full_like(seq, layout.hidden)
            sure = torch.full(seq.shape, math.inf, device=seq.device)
            for i in targets:
                start, end = self.spans[i]
                part = scores[:, start:end]
                token = self._guess(part, i)
                p = layout.parts[i]
                logp = part[..., p.offset : p.offset + p.size].log_softmax(-1).gather(-1, token[..., None])[..., 0]
                guess[:, start:end] = token + p.offset
                sure[:, start:end] = logp.float()
            seq = torch.where(still, guess, seq)
            left = int(free * math.cos(math.pi / 2 * step / self.steps)) if step < self.steps else 0
            if left:  # the least certain new guesses are hidden again
                again = sure.masked_fill(~still, math.inf).topk(left, largest=False).indices
                seq = seq.scatter(1, again, layout.hidden)
        out = list(rows)
        for i in targets:
            start, end = self.spans[i]
            out[i] = seq[:, start:end] - layout.parts[i].offset
        return out


__all__ = ["Layout", "MultimodalAutoregressiveProgram", "MultimodalMaskedProgram", "parse_parts"]
