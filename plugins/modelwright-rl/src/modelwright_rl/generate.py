"""The "Record episodes" stage: run a policy in an environment and save its episodes as a dataset.

No model is trained: the policy is random, the environment's scripted one (which knows the world), or a trained one
from a "Train policy" or "Learn from episodes" step before it (its environment then comes from the policy). So a
pipeline gets episodes to learn from offline, or a baseline to compare a trained policy with. The Runs screen shows the
return of each episode, a table of them, and a replay of the first one.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from backend.core.engines.datasets.episode_sets import save_as_dataset
from backend.core.engines.datasets.episode_steps import (
    FRAMES_DIR,
    KIND,
    EpisodesMeta,
    EpisodeSummary,
    EpisodeWriter,
)
from backend.core.engines.ml.environments import ENVIRONMENTS, environment_options, make_environment
from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped
from backend.core.pipeline.engine.plugin_stages import PluginStage, StageContext, StageInput
from modelwright_rl import policy as policies

logger = logging.getLogger(__name__)

REPLAY_FRAMES = 200  # at most this many pictures of the replayed episode
TABLE_ROWS = 100


class RecordEpisodesSettings(BaseModel):
    environment: str = Field("gridworld", pattern=r"^[a-z][a-z0-9_-]{0,63}$")
    gym_env_id: str = Field("CartPole-v1", pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}-v\d+$")
    variation: float = Field(0.0, ge=0.0, le=1.0)
    policy: Literal["scripted", "random", "trained"] = "scripted"
    policy_path: str = ""  # the trained policy, from the step before it
    episodes: int = Field(20, ge=1, le=1000)
    save_as: str = Field("", max_length=100, description="keep the episodes as a dataset of this name; empty: no")
    max_steps: int = Field(200, ge=1, le=5000)
    seed: int = Field(0, ge=0, le=2**31 - 1)
    replay: bool = True


def wait_or_stop(hooks: RunHooks) -> None:
    """Hold while the step is paused; raise TrainingStopped when it is stopped."""
    while (state := hooks.control()) == "paused":
        time.sleep(0.5)
    if state == "stopped":
        raise TrainingStopped("stopped while recording episodes")


def environment_settings(config: Any) -> dict[str, Any]:
    """The options of the chosen environment that a stage's settings fill (``environment``, ``variation``,
    ``gym_env_id``: the record and train stages share them)."""
    spec = ENVIRONMENTS.get(config.environment)
    known = set(spec.options_model.model_fields) if spec.options_model else set()
    given = {"variation": config.variation, "env_id": config.gym_env_id}
    return {k: v for k, v in given.items() if k in known}


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def record(config: RecordEpisodesSettings, context: StageContext) -> dict[str, Any]:
    trained = _trained(config)
    if trained is not None:
        config = config.model_copy(update={"environment": trained.spec["environment"]})
    spec = ENVIRONMENTS.get(config.environment)
    options = environment_settings(config)
    if trained is not None:  # the options it trained with, at this stage's variation
        options = {
            **(trained.spec.get("options") or {}),
            **({"variation": config.variation} if "variation" in options else {}),
        }
    folder = context.output_dir / "episodes"
    actions = {"kind": spec.actions.kind, "size": spec.actions.size, "low": spec.actions.low, "high": spec.actions.high}
    meta = EpisodesMeta(config.environment, options, config.policy, list(spec.observation_shape), actions)
    writer = EpisodeWriter(folder, meta)
    rng = np.random.default_rng(config.seed)
    limit = min(config.max_steps, spec.max_episode_steps)
    replayed: list[dict[str, Any]] = []  # the first episode's steps, for the replay view
    try:
        for episode in range(config.episodes):
            wait_or_stop(context.hooks)
            env: Any = make_environment(config.environment, options)
            seed = config.seed + episode
            observation, _ = env.reset(seed=seed)
            replay = config.replay and episode == 0 and hasattr(env, "render")
            total, steps, finished = 0.0, 0, False
            for t in range(limit):
                if trained is not None:
                    act = trained.act(observation)
                elif config.policy == "scripted":
                    act = env.scripted_action(observation)
                else:
                    act = env.sample_action(rng)
                frame = _save_frame(env, folder, t) if replay and t < REPLAY_FRAMES else None
                nxt, reward, terminated, truncated, _ = env.step(act)
                act, reward = _plain(act), float(reward)
                writer.step(episode, t, _plain(observation), act, reward, bool(terminated), bool(truncated))
                if frame is not None:
                    replayed.append({"frame": frame, "action": _shown(act), "reward": reward})
                total, steps, observation = total + reward, t + 1, nxt
                if terminated or truncated:
                    finished = bool(terminated)
                    break
            if replay and steps < REPLAY_FRAMES:  # where the episode ended
                replayed.append({"frame": _save_frame(env, folder, steps), "action": "end", "reward": 0.0})
            writer.end_episode(EpisodeSummary(episode, seed, round(total, 6), steps, finished))
            context.hooks.report(
                100 * (episode + 1) / config.episodes, f"Episode {episode + 1} of {config.episodes}: return {total:.3f}",
                {"return": total, "length": steps},
            )  # fmt: skip
    finally:
        writer.close()
    summaries = meta.episodes
    returns = [e.total_return for e in summaries]
    return {
        "artifacts": {KIND: str(folder)},
        "summary": f"{len(summaries)} episodes of {spec.label} ({config.policy} policy), "
        f"mean return {np.mean(returns):.3f}",
        "metrics": {
            "mean_return": round(float(np.mean(returns)), 6),
            "success_rate": round(sum(e.finished for e in summaries) / len(summaries), 6),
            "mean_length": round(float(np.mean([e.length for e in summaries])), 3),
        },
        "views": _views(summaries, replayed),
        **save_as_dataset(folder, config.save_as, context.project_id, context.execution_id, "Record episodes"),
    }


def _trained(config: RecordEpisodesSettings) -> policies.Policy | None:
    if config.policy != "trained":
        return None
    if not config.policy_path:
        raise ValueError("the trained policy comes from a Train policy step before this one; connect one")
    return policies.Policy(Path(config.policy_path))


def _shown(action: Any) -> str | float | list[float]:
    """An action as the episode viewer takes it."""
    if isinstance(action, list):
        return [float(v) for v in np.asarray(action, dtype=float).ravel()]
    return action if isinstance(action, str) else float(action)


def _save_frame(env: Any, folder: Path, t: int) -> str:
    """Save a picture of the environment; returns its path relative to the step's output folder."""
    path = folder / FRAMES_DIR / "0" / f"{t}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(env.render(), dtype=np.uint8)).save(path)
    return str(path.relative_to(folder.parent))


def _views(summaries: list[EpisodeSummary], replayed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    views: list[dict[str, Any]] = [
        {
            "viewer": "chart",
            "title": "Return per episode",
            "x_label": "Episode",
            "y_label": "Return",
            "series": [{"name": "return", "points": [[e.episode + 1, e.total_return] for e in summaries]}],
        },
        {
            "viewer": "table",
            "title": "Episodes",
            "columns": ["episode", "seed", "return", "steps", "reached the end"],
            "rows": [[e.episode + 1, e.seed, e.total_return, e.length, e.finished] for e in summaries[:TABLE_ROWS]],
        },
    ]
    if replayed:
        views.append({"viewer": "episode", "title": "First episode", "steps": replayed})
    return views


def stage() -> PluginStage:
    """Built when the plugin registers, after its environments, so the environment choices include them."""
    fields = [
        {"key": "environment", "label": "Environment", "type": "select", "default": "gridworld",
         "options": environment_options()},
        {"key": "policy", "label": "Policy", "type": "select", "default": "scripted",
         "options": [{"value": "scripted", "label": "Scripted (knows the world)"},
                     {"value": "random", "label": "Random actions"},
                     {"value": "trained", "label": "Trained (from the policy step before it)"}]},
        {"key": "episodes", "label": "Episodes", "type": "number", "min": 1, "max": 1000, "default": 20},
        {"key": "variation", "label": "Variation", "type": "number", "min": 0, "max": 1, "step": 0.1, "default": 0.0,
         "helperText": "How much the world changes between episodes (0 = the same every time)"},
        {"key": "save_as", "label": "Save as dataset", "type": "text", "default": "",
         "helperText": "A name keeps the episodes on the Datasets screen; empty keeps them with the run only"},
    ]  # fmt: skip
    advanced = [
        {"key": "max_steps", "label": "Most steps per episode", "type": "number", "min": 1, "max": 5000,
         "default": 200},
        {"key": "seed", "label": "Seed", "type": "number", "min": 0, "default": 0},
        {"key": "gym_env_id", "label": "Gymnasium environment", "type": "text", "default": "CartPole-v1",
         "helperText": "Used when the environment is Gymnasium"},
        {"key": "replay", "label": "Keep a replay of the first episode", "type": "boolean", "default": True},
    ]  # fmt: skip
    return PluginStage(
        id="record_episodes",
        name="Record episodes",
        config=RecordEpisodesSettings,
        run=record,
        fields=fields,
        advanced_fields=advanced,
        inputs=[StageInput("policy_path", policies.KIND, False)],
        produces=[KIND],
        color="#0f766e",
        icon="plugins",
    )
