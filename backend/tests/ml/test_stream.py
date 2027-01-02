"""A streamed source (D29 §5): read as it goes, split and shuffled by the seed, resumed in place."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from backend.core.engines.ml.components import COMPONENTS, ComponentSpec
from backend.core.engines.ml.evaluation.assembled_model import evaluate_assembled
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training import loop_parts
from backend.core.engines.ml.training.assembled import train_assembled
from backend.core.engines.ml.training.stream import Split, StreamSource, count

from .points_components import CLASS_NAMES, Points
from .test_assembled import _assembly, _params


class StreamedPoints(Points):
    """The same lines, one file a shard, never held together."""

    examples = None  # type: ignore[assignment]
    open_shards = 0  # how many are being read now
    most_open = 0

    def shards(self, path: str) -> list[str]:
        return sorted(str(f) for f in Path(path).glob("*.txt"))

    def read(self, shard: str) -> Iterator[dict[str, Any]]:
        with open(shard, encoding="utf-8") as lines:
            for line in lines:
                x, y, label = line.split()
                yield {"x": torch.tensor([float(x), float(y)]), "target": torch.tensor(CLASS_NAMES.index(label))}


class Numbers:
    """Shards named by how many examples they hold; an example says where it came from."""

    def read(self, shard: str) -> Iterator[dict[str, Any]]:
        name, size = shard.split(":")
        for i in range(int(size)):
            yield {"id": f"{name}{i}"}


@pytest.fixture(autouse=True)
def parts() -> Iterator[None]:
    module = Points.__module__
    entries = {
        "streamed_points": ("source", f"{__name__}:StreamedPoints"),
        "centre": ("preprocess", f"{module}:Scale"),
        "two_layers": ("model", f"{module}:Classifier"),
    }
    for name, (kind, entry) in entries.items():
        COMPONENTS.register(name, ComponentSpec(name, kind, name, entry))  # type: ignore[arg-type]
    yield
    for name in entries:
        COMPONENTS.unregister(name)


def _folder(tmp_path: Path, shards: int = 4, each: int = 40) -> str:
    folder = tmp_path / "data"
    folder.mkdir()
    for s in range(shards):
        rows = []
        for i in range(s * each, (s + 1) * each):
            x, y = (i % 7) / 7, (i % 5) / 5
            rows.append(f"{x} {y} {CLASS_NAMES[int(x + y > 0.8)]}\n")
        (folder / f"{s}.txt").write_text("".join(rows), encoding="utf-8")
    return str(folder)


def _source(shards: list[str], *, rank: int = 0, world: int = 1, buffer: int = 5, **extra: Any) -> StreamSource:
    split = Split(Numbers(), shards, seed=3)
    counts, _ = count(Numbers(), shards, 3, 0.0)
    return StreamSource(
        split,
        counts,
        dict,
        lambda examples: [e["id"] for e in examples],
        batch_size=4,
        buffer=buffer,
        rank=rank,
        world_size=world,
        **extra,
    )


def _epoch(source: StreamSource, epoch: int) -> list[str]:
    source.set_epoch(epoch)
    return [example for batch in source.batches(torch.nn.Identity()) for example in batch]


def test_every_example_comes_once_an_epoch_in_an_order_the_seed_fixes() -> None:
    shards = ["a:10", "b:7", "c:5"]
    first, again, second = _epoch(_source(shards), 1), _epoch(_source(shards), 1), _epoch(_source(shards), 2)

    assert first == again and first != second
    assert sorted(first) == sorted(second) and len(set(first)) == 22 == len(first)
    assert len(_source(shards)) == 6


@pytest.mark.parametrize("shards", [["a:8", "b:8", "c:8", "d:8"], ["a:11", "b:7", "c:5"]])
def test_processes_share_an_epoch_without_overlap_and_in_equal_parts(shards: list[str]) -> None:
    sources = [_source(shards, rank=rank, world=2) for rank in range(2)]
    seen = [_epoch(source, 1) for source in sources]

    total = sum(int(s.split(":")[1]) for s in shards)
    assert len(seen[0]) == len(seen[1]) == total // 2
    assert not set(seen[0]) & set(seen[1])
    assert len(sources[0]) == len(sources[1])


def test_a_process_opens_only_the_shards_its_part_lies_in() -> None:
    opened: list[str] = []

    class Watched(Numbers):
        def read(self, shard: str) -> Iterator[dict[str, Any]]:
            opened.append(shard[0])
            yield from super().read(shard)

    shards = ["a:30", "b:2", "c:3", "d:1", "e:4"]  # uneven
    parts, read = [], []
    for rank in range(4):
        source = _source(shards, rank=rank, world=4)
        source.train.source = Watched()
        opened.clear()
        parts.append(_epoch(source, 1))
        read.append(len(opened))

    assert [len(part) for part in parts] == [10, 10, 10, 10]
    assert len({example for part in parts for example in part}) == 40
    assert sum(read) < 4 * len(shards)

def test_the_position_is_the_batches_learnt_from_and_a_resume_continues_there() -> None:
    shards = ["a:20", "b:12"]
    whole = _epoch(_source(shards), 1)
    stopped = _source(shards, accumulation=2)
    stopped.set_epoch(1)
    batches = stopped.batches(torch.nn.Identity())
    for _ in range(4):  # the fourth is held, not learnt from, and the third is half an optimizer step
        next(batches)
    assert stopped.state_dict() == {"epoch": 1, "batches": 2}

    resumed = _source(shards, accumulation=2)
    resumed.load_state_dict(stopped.state_dict())
    assert _epoch(resumed, 1) == whole[8:]
    assert _epoch(resumed, 2) == _epoch(_source(shards), 2)
    assert _source(shards).state_dict() == {}


def test_a_failure_while_reading_reaches_the_training_thread() -> None:
    source = _source(["a:10"])

    def fail(examples: list[Any]) -> Any:
        raise KeyError("bad line")

    source.collate = fail
    with pytest.raises(KeyError, match="bad line"):
        _epoch(source, 1)


def test_it_trains_evaluates_and_validates_from_shards(tmp_path: Path) -> None:
    data = _folder(tmp_path)
    assembly = _assembly(source=_assembly().source.__class__("streamed_points"))
    trained = train_assembled(assembly, _params(data, tmp_path / "out"))

    assert trained["metrics"]["final_accuracy"] > 0.8
    assert 0 < trained["metrics"]["final_loss"] < 0.6
    assert evaluate_assembled(str(tmp_path / "out"), data, device="cpu")["metrics"]["evaluated_samples"] == 160


def test_a_run_stopped_inside_an_epoch_resumes_to_the_same_weights(tmp_path: Path) -> None:
    data = _folder(tmp_path)
    assembly = _assembly(source=_assembly().source.__class__("streamed_points"), shuffle_buffer=16)
    train_assembled(assembly, _params(data, tmp_path / "whole", num_epochs=2, validation_split=0.0))

    asked = [0]

    def control() -> str:
        asked[0] += 1
        return "stopped" if asked[0] > 7 else "running"

    train_assembled(
        assembly, _params(data, tmp_path / "part", num_epochs=2, validation_split=0.0), RunHooks(control=control)
    )
    train_assembled(
        assembly,
        _params(data, tmp_path / "part", num_epochs=2, validation_split=0.0, resume_from=str(tmp_path / "part")),
    )

    whole, resumed = (
        load_file(tmp_path / "whole" / "model.safetensors"),
        load_file(tmp_path / "part" / "model.safetensors"),
    )
    for name, weights in whole.items():
        torch.testing.assert_close(resumed[name], weights)


def test_the_losses_of_a_long_epoch_are_not_all_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loop_parts, "FOLD", 4)
    losses = loop_parts.Losses()
    for value in range(10):
        losses.add(torch.tensor(float(value)), weight=2)

    assert (len(losses), losses.weight, losses.mean(), losses.finite()) == (10, 20, 4.5, True)
    assert len(losses._losses) == 2
    for value in (float("nan"), 1.0, 1.0):
        losses.add(torch.tensor(value))
    assert not losses.finite()
