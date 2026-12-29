"""The "Record demonstrations" stage: a simulated robot does its task, and every step is kept with its pictures.

The scripted policy knows the world and succeeds; the random one gives failures to compare with. With
``action_noise`` the scripted robot carries out a noisy version of each action while the demonstration keeps the
scripted one (as in DART): the episodes then show how to get back on track, which a policy learned from them needs,
since its own small mistakes take it to states a perfect demonstrator never visits. Each episode keeps
the instruction, the state, the action and one picture per camera at every step. Evaluation settings (spread of the
objects, light, new phrasings of the instruction) are the environment's own options, so the same stage records
training data and harder test data.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from backend.core.engines.datasets.demonstrations import KIND, DemoMeta, DemoWriter
from backend.core.engines.datasets.episode_sets import save_as_dataset
from backend.core.engines.ml.environments import ENVIRONMENTS, make_environment
from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped
from backend.core.pipeline.engine.plugin_stages import PluginStage, StageContext

ROBOT_TAG = "cameras"  # environments with this tag have cameras and instructions
REPLAY_DIR, REPLAY_FRAMES = "replay", 200
TABLE_ROWS = 100


class RecordDemonstrationsSettings(BaseModel):
    environment: str = Field("block_pusher", pattern=r"^[a-z][a-z0-9_-]{0,63}$")
    policy: Literal["scripted", "random"] = "scripted"
    episodes: int = Field(50, ge=1, le=2000)
    save_as: str = Field("", max_length=100, description="keep the episodes as a dataset of this name; empty: no")
    variation: float = Field(0.5, ge=0.0, le=1.0)
    lighting: float = Field(0.0, ge=0.0, le=1.0)
    new_phrasings: bool = False
    image_size: int = Field(64, ge=16, le=128)
    max_steps: int = Field(200, ge=1, le=2000)
    seed: int = Field(0, ge=0, le=2**31 - 1)
    replay: bool = True
    action_noise: float = Field(0.3, ge=0.0, le=2.0, description="scripted: noise on the actions carried out")


def robot_options() -> list[dict[str, str]]:
    """The environments this stage can record: those with cameras and instructions."""
    return [{"value": s.id, "label": s.label} for s in map(ENVIRONMENTS.get, ENVIRONMENTS) if ROBOT_TAG in s.tags]


def wait_or_stop(hooks: RunHooks, doing: str) -> None:
    while (state := hooks.control()) == "paused":
        time.sleep(0.5)
    if state == "stopped":
        raise TrainingStopped(f"stopped while {doing}")


def record(config: RecordDemonstrationsSettings, context: StageContext) -> dict[str, Any]:
    spec = ENVIRONMENTS.get(config.environment)
    if ROBOT_TAG not in spec.tags:
        raise ValueError(f"The {spec.label} environment has no cameras; pick a robot environment")
    known = set(spec.options_model.model_fields) if spec.options_model else set()
    options = {k: v for k, v in config.model_dump().items() if k in known}
    folder = context.output_dir / KIND
    probe: Any = make_environment(config.environment, options)
    cameras = {name: [config.image_size, config.image_size] for name in probe.cameras}
    action = {"kind": spec.actions.kind, "size": spec.actions.size, "low": spec.actions.low, "high": spec.actions.high,
              "names": [f"action_{i + 1}" for i in range(spec.actions.size)]}  # fmt: skip
    meta = DemoMeta(config.environment, f"simulation:{config.environment}", 10.0, cameras, list(probe.state_names),
                    action, options)  # fmt: skip
    writer = DemoWriter(folder, meta)
    rng = np.random.default_rng(config.seed)
    noisy = config.policy == "scripted" and config.action_noise > 0
    limit = min(config.max_steps, spec.max_episode_steps)
    replayed: list[dict[str, Any]] = []
    first_pictures: list[str] = []
    for episode in range(config.episodes):
        wait_or_stop(context.hooks, "recording demonstrations")
        env: Any = make_environment(config.environment, options)
        observation, _ = env.reset(seed=config.seed + episode)
        states, actions, rewards, done_actions = [], [], [], []
        images: dict[str, list[np.ndarray]] = {name: [] for name in cameras}
        done = False
        for t in range(limit):
            act = env.scripted_action(observation) if config.policy == "scripted" else env.sample_action(rng)
            for name in cameras:
                images[name].append(env.camera(name, config.image_size))
            if config.replay and episode == 0 and t < REPLAY_FRAMES:
                replayed.append({"frame": _save(env.render(), context.output_dir, f"{REPLAY_DIR}/{t}.png"),
                                 "action": [round(float(a), 4) for a in np.ravel(act)]})  # fmt: skip
            states.append(observation)
            actions.append(act)
            carried_out = act
            if noisy:  # the label stays the scripted action
                carried_out = list(np.clip(np.asarray(act) + rng.normal(0, config.action_noise, len(act)), -1, 1))
            done_actions.append(carried_out)
            observation, reward, done, truncated, _ = env.step(carried_out)
            rewards.append(reward)
            if replayed and episode == 0 and t < REPLAY_FRAMES:
                replayed[-1]["reward"] = float(reward)
            if done or truncated:
                break
        writer.add(env.instruction, np.asarray(states), np.asarray(actions),
                   {k: np.stack(v) for k, v in images.items()}, np.asarray(rewards), bool(done),
                   np.asarray(done_actions) if noisy else None)  # fmt: skip
        if episode < 4:  # noqa: PLR2004
            first_pictures += [
                _save(images[name][0], context.output_dir, f"first/{episode}_{name}.png") for name in cameras
            ]
        context.hooks.report(100 * (episode + 1) / config.episodes, f"Episode {episode + 1} of {config.episodes}", {})
    writer.close()
    successes = [e.success for e in meta.episodes]
    metrics = {
        "episodes": len(meta.episodes),
        "success_rate": round(sum(bool(s) for s in successes) / len(successes), 6),
        "mean_length": round(float(np.mean([e.length for e in meta.episodes])), 3),
        "instructions": len({e.instruction for e in meta.episodes}),
    }
    return {
        "artifacts": {KIND: str(folder)},
        "summary": f"{len(meta.episodes)} demonstrations of {spec.label} ({config.policy}), "
        f"{metrics['success_rate']:.0%} succeeded, cameras {', '.join(cameras)}",
        "metrics": metrics,
        "views": _views(meta, first_pictures, list(cameras), replayed),
        **save_as_dataset(folder, config.save_as, context.project_id, context.execution_id, "Record demonstrations"),
    }


def _save(picture: np.ndarray, out_dir: Path, name: str) -> str:
    path = out_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(picture, dtype=np.uint8)).save(path)
    return name


def _views(
    meta: DemoMeta, pictures: list[str], cameras: list[str], replayed: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    captions = [f"episode {i // len(cameras) + 1}, {cameras[i % len(cameras)]}" for i in range(len(pictures))]
    views: list[dict[str, Any]] = [
        {"viewer": "image_grid", "title": "What the cameras see at the start", "files": pictures, "captions": captions},
        {
            "viewer": "table",
            "title": "Demonstrations",
            "columns": ["episode", "instruction", "steps", "succeeded"],
            "rows": [[e.episode + 1, e.instruction, e.length, e.success] for e in meta.episodes[:TABLE_ROWS]],
        },
    ]
    if replayed:
        views.append({"viewer": "episode", "title": f"Episode 1: {meta.episodes[0].instruction}", "steps": replayed})
    return views


def stage() -> PluginStage:
    """Built when the plugin registers, after its environments, so the choices include them."""
    fields = [
        {"key": "environment", "label": "Robot", "type": "select", "default": "block_pusher",
         "options": robot_options()},
        {"key": "policy", "label": "Policy", "type": "select", "default": "scripted",
         "options": [{"value": "scripted", "label": "Scripted (knows the world)"},
                     {"value": "random", "label": "Random actions"}]},
        {"key": "episodes", "label": "Episodes", "type": "number", "min": 1, "max": 2000, "default": 50},
        {"key": "variation", "label": "Object spread", "type": "number", "min": 0, "max": 1, "step": 0.1,
         "default": 0.5, "helperText": "How far apart the objects' starts spread"},
        {"key": "save_as", "label": "Save as dataset", "type": "text", "default": "",
         "helperText": "A name keeps the episodes on the Datasets screen; empty keeps them with the run only"},
    ]  # fmt: skip
    advanced = [
        {"key": "lighting", "label": "Light changes", "type": "number", "min": 0, "max": 1, "step": 0.1,
         "default": 0.0},
        {"key": "new_phrasings", "label": "New phrasings of the instruction", "type": "boolean", "default": False},
        {"key": "image_size", "label": "Picture size (pixels)", "type": "number", "min": 16, "max": 128,
         "default": 64},
        {"key": "max_steps", "label": "Most steps per episode", "type": "number", "min": 1, "max": 2000,
         "default": 200},
        {"key": "action_noise", "label": "Noise on carried-out actions (scripted)", "type": "number", "min": 0,
         "max": 2, "step": 0.1, "default": 0.3,
         "helperText": "The robot carries out a noisy action but the scripted one is kept, so the demonstrations show "
         "how to recover from small mistakes"},
        {"key": "seed", "label": "Seed", "type": "number", "min": 0, "default": 0},
        {"key": "replay", "label": "Keep a replay of the first episode", "type": "boolean", "default": True},
    ]  # fmt: skip
    return PluginStage(
        id="record_demonstrations",
        name="Record demonstrations",
        config=RecordDemonstrationsSettings,
        run=record,
        fields=fields,
        advanced_fields=advanced,
        produces=[KIND],
        color="#7c3aed",
        icon="plugins",
    )
