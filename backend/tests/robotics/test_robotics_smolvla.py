"""The "Fine-tune SmolVLA" stage of ``modelwright-robotics`` on a tiny SmolVLA with random weights, written in the
published layout, so nothing is downloaded. (The real weights were compared with the original code by hand.)"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from first_party_plugins import registered

from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES, StageContext
from backend.core.pipeline.engine.viewers import check_views

TINY = {
    "type": "smolvla", "max_state_dim": 16, "max_action_dim": 6, "num_vlm_layers": 2, "num_steps": 3,
    "tokenizer_max_length": 12, "width": 32, "heads": 4, "key_value_heads": 2, "head_size": 8, "feed_forward": 48,
    "vocabulary": 40, "image_size": 32, "patch_size": 8, "vision_width": 16, "vision_layers": 1, "vision_heads": 2,
    "vision_feed_forward": 24, "shuffle": 2,
}  # fmt: skip


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[Any]:
    with registered("modelwright-robotics") as module:
        yield module


def _run(stage_id: str, out: Path, settings: dict[str, Any], control: Any = lambda: None) -> dict[str, Any]:
    stage = PLUGIN_STAGES.get(stage_id)
    result: dict[str, Any] = stage.run(
        stage.config.model_validate(settings), StageContext(out, RunHooks(control=control), "default")
    )
    return result


@pytest.fixture(scope="module")
def demonstrations(plugin: Any, tmp_path_factory: pytest.TempPathFactory) -> str:
    out = tmp_path_factory.mktemp("demos")
    settings = {"episodes": 3, "image_size": 16, "replay": False}
    return str(_run("record_demonstrations", out, settings)["artifacts"]["demonstrations"])


@pytest.fixture(scope="module")
def published(plugin: Any, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny model and a tokenizer under the names the published ones have."""
    from modelwright_robotics import smolvla
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers

    torch.manual_seed(0)
    folder = tmp_path_factory.mktemp("hub") / "lerobot__smolvla_base@abc123"
    folder.mkdir()
    net = smolvla.SmolVLA(smolvla.SmolVLAConfig.model_validate(TINY))
    weights = {}
    for name, value in net.state_dict().items():
        theirs = next(t + name[len(o) :] for t, o in smolvla.RENAMED if name.startswith(o))
        weights[theirs] = value.contiguous()
    weights["model.vlm_with_expert.vlm.lm_head.weight"] = torch.zeros(2, 2)  # published, and not needed
    save_file(weights, str(folder / smolvla.WEIGHTS_FILE))
    (folder / smolvla.CONFIG_FILE).write_text(json.dumps({**TINY, "chunk_size": 50}))
    words = ["[UNK]", "push", "the", "red", "blue", "green", "yellow", "block", "to", "circle"]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(folder / smolvla.TOKENIZER_FILE))
    return folder


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch, published: Path) -> list[str]:
    from modelwright_robotics import smolvla

    asked: list[str] = []
    monkeypatch.setattr(smolvla, "download", lambda ref, files, root: asked.append(ref) or published)
    return asked


def _inputs(net: Any, chunk: int = 5) -> tuple[Any, ...]:
    torch.manual_seed(1)
    pictures = [net.picture_tokens(torch.rand(2, 3, 16, 16)) for _ in range(2)]
    words = torch.tensor([[1, 2, 3, -1, -1], [1, 2, 4, 7, 8]])
    return torch.randn(2, 4), pictures, words, torch.randn(2, chunk, 2), torch.ones(2, chunk)


def test_the_published_layout_loads_and_only_the_acting_half_trains(published: Path) -> None:
    from modelwright_robotics import smolvla

    net = smolvla.load_published(published).prepare(torch.device("cpu"))
    before = {k: v.clone() for k, v in net.state_dict().items()}
    state, pictures, words, target, mask = _inputs(net)
    noise, time = torch.randn(2, 5, 6), torch.tensor([0.3, 0.8])
    optimizer = torch.optim.Adam(net.trained(), lr=3e-3)
    losses = []
    for _ in range(40):
        loss = net.loss(state, pictures, words, target, mask, noise, time)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.3 * losses[0], losses[::8]
    changed = {k for k, v in net.state_dict().items() if not torch.equal(v, before[k])}
    assert changed and not any(k.startswith(smolvla.FROZEN) for k in changed)
    assert {k.split(".")[0] for k in changed} >= {"expert", "state_proj", "action_in_proj", "action_out_proj"}


def test_an_action_sees_the_ones_before_it_and_no_padding(published: Path) -> None:
    from modelwright_robotics import smolvla

    net = smolvla.load_published(published).prepare(torch.device("cpu"))
    state, pictures, words, _, _ = _inputs(net)
    noisy, time = torch.randn(2, 5, 6), torch.tensor([0.5, 0.5])
    with torch.no_grad():
        first = net.velocity(net.prefix(pictures, words, state), noisy, time)
        later = noisy.clone()
        later[:, 3:] += 1.0
        second = net.velocity(net.prefix(pictures, words, state), later, time)
        assert torch.allclose(first[:, :3], second[:, :3], atol=1e-5) and not torch.allclose(
            first[:, 3:], second[:, 3:]
        )
        longer = torch.cat([words, torch.full((2, 3), -1)], dim=1)
        assert torch.allclose(first, net.velocity(net.prefix(pictures, longer, state), noisy, time), atol=1e-5)
        other = words.clone()
        other[0, 2] = 4  # "blue" for "red"
        assert not torch.allclose(first[0], net.velocity(net.prefix(pictures, other, state), noisy, time)[0], atol=1e-5)


def test_pictures_are_padded_not_stretched() -> None:
    from modelwright_robotics.smolvla import fit_pictures

    fitted = fit_pictures(torch.ones(1, 3, 8, 16), 32)
    assert fitted.shape == (1, 3, 32, 32)
    assert (fitted[:, :, :16] == -1).all() and (fitted[:, :, 16:] == 1).all()


@pytest.mark.parametrize("cached", [True, False])
def test_it_learns_through_the_stage_and_is_evaluated(
    tmp_path: Path, demonstrations: str, hub: list[str], monkeypatch: pytest.MonkeyPatch, cached: bool
) -> None:
    from modelwright_robotics import finetune, smolvla

    if not cached:
        monkeypatch.setattr(finetune, "CPU_CACHE_BYTES", 0)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (0, 0))
    settings = {"demonstrations_path": demonstrations, "steps": 6, "batch_size": 4, "chunk": 6, "execute": 3}
    learned = _run("finetune_smolvla", tmp_path / "learn", settings)
    assert hub == [smolvla.BASE_MODEL, smolvla.TOKENIZER_REPO]
    folder = Path(learned["artifacts"]["robot_policy"])
    config = json.loads((folder / "config.json").read_text())
    assert (config["method"], config["chunk"], config["execute"]) == ("smolvla", 6, 3)
    assert config["base"] == "hf://lerobot/smolvla_base@abc123"
    assert 0 < config["metrics"]["trained_parameters"] < config["metrics"]["parameters"]
    assert {f.name for f in folder.iterdir()} == {
        "config.json", "smolvla.json", "tokenizer.json", "weights.safetensors",
    }  # fmt: skip
    assert check_views(learned["views"], tmp_path / "learn")[0]["viewer"] == "chart"
    report = _run("evaluate_robot_policy", tmp_path / "eval", {"policy_path": str(folder), "episodes": 1,
                                                               "conditions": "seen", "replay": False})  # fmt: skip
    assert "success_seen" in report["metrics"]
    assert len(hub) == 2  # acting downloads nothing


def test_the_rate_warms_up_and_decays() -> None:
    from modelwright_robotics.finetune import FINAL_RATE, rate

    assert rate(0, 1000) == 0.01 and rate(99, 1000) == 1.0 and rate(100, 1000) == 1.0
    assert rate(999, 1000) == pytest.approx(FINAL_RATE, abs=1e-3) and rate(0, 1) == 1.0


def test_wrong_settings_robots_and_models_are_explained(
    tmp_path: Path, demonstrations: str, hub: list[str], published: Path
) -> None:
    from modelwright_robotics import smolvla

    config = PLUGIN_STAGES.get("finetune_smolvla").config
    for bad in ("/data/model", "hf://no-owner", "https://example.org/model"):
        with pytest.raises(ValueError):
            config.model_validate({"base_model": bad})
    with pytest.raises(ValueError, match="connect a Record demonstrations"):
        _run("finetune_smolvla", tmp_path / "none", {})
    with pytest.raises(TrainingStopped):
        _run("finetune_smolvla", tmp_path / "stop", {"demonstrations_path": demonstrations, "steps": 3},
             control=lambda: "stopped")  # fmt: skip
    meta = Path(demonstrations) / "demonstrations.json"
    raw = json.loads(meta.read_text())
    wide = tmp_path / "wide"
    wide.mkdir()
    (wide / meta.name).write_text(json.dumps({**raw, "state_names": [f"s{i}" for i in range(17)]}))
    with pytest.raises(ValueError, match="17 state numbers; the pretrained model takes at most 16"):
        _run("finetune_smolvla", tmp_path / "wide_out", {"demonstrations_path": str(wide)})
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({**TINY, "type": "act"}))
    with pytest.raises(smolvla.SmolVLAError, match="not a SmolVLA"):
        smolvla.read_config(other)
    (other / "config.json").write_text(json.dumps({**TINY, "width": 64}))
    (other / "model.safetensors").write_bytes((published / "model.safetensors").read_bytes())
    with pytest.raises(smolvla.SmolVLAError, match="do not fit"):
        smolvla.load_published(other)
