"""Training programs (VAE, diffusion), the program registry, and the shared optimisation options (CPU, tiny models)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training import programs
from backend.core.engines.ml.training.optim import EMA, OptimizerError, build_param_groups, parse_lr_multipliers
from backend.core.engines.ml.training.options import DistributedConfig, OptimExtras
from backend.core.engines.ml.training.programs import PROGRAMS, ProgramError, ProgramParams, run_program
from backend.core.engines.model_studio.mgir import ModelPackage


def _node(node_id: str, op: str, **params: Any) -> dict[str, Any]:
    return {"id": node_id, "op": op, "params": params}


def _csv(path: Path, rows: int = 256) -> Path:
    rng = np.random.default_rng(0)
    pd.DataFrame(rng.normal(loc=[2.0, -1.0], scale=[0.5, 1.0], size=(rows, 2)), columns=["a", "b"]).to_csv(
        path, index=False
    )
    return path


def vae_package(features: int = 2, latent: int = 2) -> dict[str, Any]:
    return {
        "name": "toy_vae",
        "symbols": {"B": {"example": 8}},
        "submodels": {"model": {"definition": "Vae"}},
        "definitions": {
            "Vae": {
                "inputs": [{"name": "x", "type": {"dtype": "float32", "shape": ["B", features]}}],
                "outputs": [{"name": "recon"}, {"name": "mu"}, {"name": "logvar"}],
                "nodes": [
                    _node("enc", "core.nn.Linear@1", in_features=features, out_features=16),
                    _node("act", "core.act.ReLU@1"),
                    _node("fmu", "core.nn.Linear@1", in_features=16, out_features=latent),
                    _node("flv", "core.nn.Linear@1", in_features=16, out_features=latent),
                    _node("z", "pack.vae.Reparameterize@1"),
                    _node("dec", "core.nn.Linear@1", in_features=latent, out_features=features),
                ],
                "edges": [
                    {"src": "$in:x", "dst": "enc:x"},
                    {"src": "enc:out", "dst": "act:x"},
                    {"src": "act:out", "dst": "fmu:x"},
                    {"src": "act:out", "dst": "flv:x"},
                    {"src": "fmu:out", "dst": "z:mu"},
                    {"src": "flv:out", "dst": "z:logvar"},
                    {"src": "z:out", "dst": "dec:x"},
                    {"src": "dec:out", "dst": "$out:recon"},
                    {"src": "fmu:out", "dst": "$out:mu"},
                    {"src": "flv:out", "dst": "$out:logvar"},
                ],
            }
        },
    }


def diffusion_package(features: int = 2, hidden: int = 32) -> dict[str, Any]:
    return {
        "name": "toy_ddpm",
        "symbols": {"B": {"example": 8}},
        "submodels": {"model": {"definition": "Eps"}},
        "definitions": {
            "Eps": {
                "inputs": [
                    {"name": "x", "type": {"dtype": "float32", "shape": ["B", features]}},
                    {"name": "t", "type": {"dtype": "int64", "shape": ["B"]}},
                ],
                "outputs": [{"name": "eps"}],
                "nodes": [
                    _node("temb", "pack.diffusion.TimestepEmbedding@1", dim=16, hidden=hidden),
                    _node("xin", "core.nn.Linear@1", in_features=features, out_features=hidden),
                    _node("sum", "core.math.add@1"),
                    _node("act", "core.act.ReLU@1"),
                    _node("fc", "core.nn.Linear@1", in_features=hidden, out_features=hidden),
                    _node("act2", "core.act.ReLU@1"),
                    _node("fout", "core.nn.Linear@1", in_features=hidden, out_features=features),
                ],
                "edges": [
                    {"src": "$in:t", "dst": "temb:t"},
                    {"src": "$in:x", "dst": "xin:x"},
                    {"src": "xin:out", "dst": "sum:a"},
                    {"src": "temb:out", "dst": "sum:b"},
                    {"src": "sum:out", "dst": "act:x"},
                    {"src": "act:out", "dst": "fc:x"},
                    {"src": "fc:out", "dst": "act2:x"},
                    {"src": "act2:out", "dst": "fout:x"},
                    {"src": "fout:out", "dst": "$out:eps"},
                ],
            }
        },
    }


def _params(tmp_path: Path, program: str, package: dict[str, Any], **kw: Any) -> ProgramParams:
    kw.setdefault("num_epochs", 3)
    return ProgramParams(
        program=program,
        package=package,
        dataset_path=str(_csv(tmp_path / "d.csv")),
        output_dir=str(tmp_path / "out"),
        device="cpu",
        batch_size=32,
        learning_rate=3e-3,
        **kw,
    )


def test_registry_lists_the_programs_and_refuses_an_unbuilt_one(monkeypatch: pytest.MonkeyPatch) -> None:
    # An installed plugin may have added its own; which tests ran before this one decides whether it is loaded.
    own = {n: spec for n in PROGRAMS if (spec := PROGRAMS.get(n)).entry.startswith("backend.")}
    names = {n: spec.available for n, spec in own.items()}
    assert names == {
        "supervised": True,
        "gan": True,
        "vae": True,
        "diffusion": True,
        "flow_matching": True,
        "language_modeling": True,
        "masked_language_modeling": True,
        "records": True,
        "seq2seq": True,
        "tokenizer": True,
        "token_autoregressive": True,
        "token_masked": True,
        "ctc": True,
        "multimodal_autoregressive": True,
        "multimodal_masked": True,
    }
    unbuilt = programs.ProgramSpec("later", "Later", "Not yet", "", available=False)
    monkeypatch.setattr(programs.PROGRAMS, "get", lambda name: unbuilt)
    with pytest.raises(ProgramError, match="not built"):
        run_program(ProgramParams(program="later", dataset_path="x", output_dir="y"))


def test_vae_trains_reconstruction_and_kl(tmp_path: Path) -> None:
    result = run_program(_params(tmp_path, "vae", vae_package(), num_epochs=15))
    first, last = result["history"][0], result["history"][-1]
    assert last["train_recon"] < first["train_recon"]
    assert {"train_kl", "val_loss"} <= set(last)
    assert (tmp_path / "out" / "weights.safetensors").exists() and result["task"] == "vae"
    assert not (tmp_path / "out" / "checkpoint.pt").exists()


def test_vae_refuses_a_graph_without_the_vae_outputs(tmp_path: Path) -> None:
    package = vae_package()
    package["definitions"]["Vae"]["outputs"][0]["name"] = "y"
    package["definitions"]["Vae"]["edges"][-3]["dst"] = "$out:y"
    with pytest.raises(Exception, match="recon"):
        run_program(_params(tmp_path, "vae", package))


def test_diffusion_learns_and_samples(tmp_path: Path) -> None:
    result = run_program(_params(tmp_path, "diffusion", diffusion_package(), num_epochs=60, options={"timesteps": 50}))
    assert result["history"][-1]["train_loss"] < result["history"][0]["train_loss"]
    assert result["moment_gap"] < 1.0  # standardised data; noise from an untrained model is far off
    assert (tmp_path / "out" / "diffusion.json").exists()


@pytest.mark.parametrize("t_dtype", ["int64", "float32"])
def test_flow_matching_learns_the_shape_of_the_data_and_samples(tmp_path: Path, t_dtype: str) -> None:
    from safetensors.torch import load_file

    from backend.core.engines.ml.runtime import graph_runtime
    from backend.core.engines.model_studio.generative import flow_sample

    # Two strongly correlated columns: standardised, each looks like the noise, so only learning recovers the link.
    rng = np.random.default_rng(0)
    a = rng.normal(size=512)
    pd.DataFrame({"a": a, "b": a + 0.3 * rng.normal(size=512)}).to_csv(tmp_path / "c.csv", index=False)
    package = diffusion_package()
    package["definitions"]["Eps"]["inputs"][1]["type"]["dtype"] = t_dtype
    params = _params(tmp_path, "flow_matching", package, num_epochs=40, options={"steps": 20})
    params.dataset_path = str(tmp_path / "c.csv")
    result = run_program(params)
    assert result["task"] == "flow_matching" and result["sampling_steps"] == 20 and result["moment_gap"] < 0.5
    assert result["history"][-1]["train_loss"] < result["history"][0]["train_loss"]
    settings = json.loads((tmp_path / "out" / "flow_matching.json").read_text())
    assert settings == {"steps": 20, "time_scale": 1000.0, "x_first": True, "int_t": t_dtype == "int64"}

    model = graph_runtime.build_model(tmp_path / "out")
    model.load_state_dict(load_file(str(tmp_path / "out" / "weights.safetensors")))
    samples = flow_sample(model, [2], 1000, 20, 1000.0, int_t=t_dtype == "int64", seed=1).numpy()
    assert np.corrcoef(samples.T)[0, 1] > 0.8  # the data's is 0.96; noise has none


def test_flow_matching_refuses_a_graph_without_a_timestep(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="two inputs"):
        run_program(_params(tmp_path, "flow_matching", vae_package()))
    with pytest.raises(Exception, match="steps must be at least 1"):
        run_program(_params(tmp_path, "flow_matching", diffusion_package(), options={"steps": 0}))


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_stop_keeps_a_checkpoint_and_resume_finishes(tmp_path: Path, optimizer: str) -> None:
    calls = {"n": 0}

    def control() -> str | None:
        calls["n"] += 1
        return "stopped" if calls["n"] > 10 else None

    package = vae_package()
    settings = {"num_epochs": 4, "optimizer": optimizer}
    stopped = run_program(_params(tmp_path, "vae", package, **settings), RunHooks(control=control))
    assert stopped["stopped_early"] and (tmp_path / "out" / "checkpoint.pt").exists()
    resumed = run_program(_params(tmp_path, "vae", package, **settings, resume_from=str(tmp_path / "out")))
    assert resumed["resumed_from"] and resumed["epochs"] == 4 and not resumed["stopped_early"]


def test_pause_blocks_until_resumed(tmp_path: Path) -> None:
    signals = iter(["paused", "paused", None])
    seen: list[str] = []

    def control() -> str | None:
        value = next(signals, None)
        if value:
            seen.append(value)
        return value

    programs.PAUSE_POLL_SECONDS = 0.01
    result = run_program(_params(tmp_path, "vae", vae_package(), num_epochs=1), RunHooks(control=control))
    assert seen == ["paused", "paused"] and not result["stopped_early"]


def test_ema_gradient_accumulation_and_amp_fallback_are_recorded(tmp_path: Path) -> None:
    result = run_program(
        _params(
            tmp_path,
            "vae",
            vae_package(),
            gradient_accumulation_steps=2,
            mixed_precision="fp16",
            extras=OptimExtras(ema_decay=0.9, deterministic=True),
            optimizer="rmsprop",
        )
    )
    assert result["ema_decay"] == 0.9 and result["gradient_accumulation_steps"] == 2
    assert result["precision"] == "no" and "fp16 needs a GPU" in result["precision_note"]
    assert result["determinism"]["deterministic"] and result["optimizer"] == "rmsprop"
    assert not torch.are_deterministic_algorithms_enabled()  # restored after the run
    assert result["steps"] == 3 * 4  # 224 train rows / 32 = 7 micro-batches -> 4 updates per epoch


def test_bf16_runs_on_cpu(tmp_path: Path) -> None:
    result = run_program(_params(tmp_path, "vae", vae_package(), mixed_precision="bf16", num_epochs=1))
    assert result["precision"] == "bf16"


def test_param_groups_split_decay_and_learning_rates() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.LayerNorm(4), torch.nn.Linear(4, 1))
    groups = build_param_groups(model, 0.1, 0.01, no_decay_bias_norm=True, lr_multipliers="0.=0.5")
    by = {(g["lr"], g["weight_decay"]): len(g["params"]) for g in groups}
    assert by == {(0.05, 0.01): 1, (0.05, 0.0): 1, (0.1, 0.01): 1, (0.1, 0.0): 3}
    with pytest.raises(OptimizerError, match="match no parameter"):
        build_param_groups(model, 0.1, 0.01, lr_multipliers="nothing=2")
    with pytest.raises(OptimizerError, match="pattern=factor"):
        parse_lr_multipliers("oops")


def test_ema_averages_and_restores() -> None:
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.constant_(model.weight, 1.0)
    ema = EMA(model, 0.5)
    ema.updates = 1000  # past the warm-up
    torch.nn.init.constant_(model.weight, 3.0)
    ema.update(model)
    with ema.applied(model):
        assert float(model.weight) == pytest.approx(2.0)
    assert float(model.weight) == 3.0


def test_distributed_config_world_size() -> None:
    cfg = DistributedConfig(distributed_strategy="ddp", num_processes=2, num_nodes=2)
    assert cfg.world_size == 4 and cfg.is_distributed and not DistributedConfig().is_distributed


def test_package_models_validate() -> None:
    ModelPackage.model_validate(vae_package())
    ModelPackage.model_validate(diffusion_package())
