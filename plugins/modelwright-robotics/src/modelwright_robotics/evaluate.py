"""The "Evaluate robot policy" stage: a robot policy in simulation, under conditions it did and did not learn in.

Each condition changes the simulated robot's options from the ones in its demonstrations: ``seen`` keeps them,
``positions`` spreads the objects' starts as far as they go, ``lighting`` changes the light, ``phrasings`` words the
instruction in new ways. Seeds start at 100000, so no episode repeats one it learned from. Reported per condition:
the success rate and the mean number of steps; the Runs screen shows them with a replay of a failure when there is
one, else of the first episode.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, field_validator

from backend.core.engines.ml.environments import ENVIRONMENTS, make_environment
from backend.core.engines.ml.evaluation.policy_report import REPORT_KIND, Condition, write_policy_report
from backend.core.engines.ml.runtime.hooks import TrainingStopped
from backend.core.pipeline.engine.plugin_stages import PluginStage, StageContext, StageInput
from modelwright_robotics import robot_policy

FIRST_SEED = 100_000
REPLAY_FRAMES = 200
CONDITIONS: dict[str, tuple[str, dict[str, Any]]] = {
    "seen": ("As in the demonstrations", {}),
    "positions": ("Objects anywhere", {"variation": 1.0}),
    "lighting": ("Changed light", {"lighting": 0.8}),
    "phrasings": ("New phrasings", {"new_phrasings": True}),
}


class EvaluateRobotPolicySettings(BaseModel):
    policy_path: str = ""  # filled from the step before it
    conditions: str = Field("seen, positions, lighting, phrasings", max_length=200)
    episodes: int = Field(20, ge=1, le=500, description="episodes per condition")
    replay: bool = True

    @field_validator("conditions")
    @classmethod
    def _known(cls, value: str) -> str:
        names = [n.strip() for n in value.split(",") if n.strip()]
        unknown = [n for n in names if n not in CONDITIONS]
        if not names or unknown:
            raise ValueError(f"conditions are a comma-separated choice of {', '.join(CONDITIONS)}")
        return ", ".join(dict.fromkeys(names))

    def names(self) -> list[str]:
        return [n.strip() for n in self.conditions.split(",")]


def evaluate(config: EvaluateRobotPolicySettings, context: StageContext) -> dict[str, Any]:
    if not config.policy_path:
        raise ValueError("no policy to evaluate: connect a Learn from demonstrations step")
    acting = robot_policy.RobotPolicy(Path(config.policy_path))
    source = acting.config.source
    if not source.startswith("simulation:"):
        raise ValueError(f"the policy learned from {source}, not from a simulated robot: there is no simulation of "
                         "that robot to evaluate it in")  # fmt: skip
    env_id = source.split(":", 1)[1]
    spec = ENVIRONMENTS.get(env_id)
    known = set(spec.options_model.model_fields) if spec.options_model else set()
    rows: list[dict[str, Any]] = []
    conditions: list[Condition] = []
    replayed: list[dict[str, Any]] = []  # a failure's steps when there is one, else the first episode's
    replay_title, failure_kept = "", False
    total = len(config.names()) * config.episodes
    for ci, name in enumerate(config.names()):
        label, change = CONDITIONS[name]
        options = {**acting.config.options, **{k: v for k, v in change.items() if k in known}}
        wins, lengths, returns = [], [], []
        for e in range(config.episodes):
            while (state := context.hooks.control()) == "paused":
                time.sleep(0.5)
            if state == "stopped":
                raise TrainingStopped("stopped while evaluating a robot policy")
            env: Any = make_environment(env_id, options)
            observation, _info = env.reset(seed=FIRST_SEED + e)
            acting.reset()
            frames: list[dict[str, Any]] = []
            done, steps, total_return = False, 0, 0.0
            for t in range(spec.max_episode_steps):
                images = {c: env.camera(c, acting.config.image_size) for c in acting.config.cameras}
                action = acting.act(observation, images, env.instruction)
                if config.replay and not failure_kept and t < REPLAY_FRAMES:
                    frames.append({"picture": env.render(), "action": [round(a, 4) for a in action]})
                observation, reward, done, truncated, _ = env.step(action)
                steps, total_return = t + 1, total_return + float(reward)
                if frames:
                    frames[-1]["reward"] = float(reward)
                if done or truncated:
                    break
            wins.append(done)
            lengths.append(steps)
            returns.append(total_return)
            if frames and (not done or not replayed):  # the first failure is the most telling replay
                failure_kept = not done
                replayed = [{"frame": _save(f.pop("picture"), context.output_dir, f"replay/{t}.png"), **f}
                            for t, f in enumerate(frames)]  # fmt: skip
                replay_title = f"{'A failure' if not done else 'An episode'} ({label}): {env.instruction}"
            context.hooks.report(100 * (ci * config.episodes + e + 1) / total, f"{label}: episode {e + 1}", {})
        conditions.append(Condition(label, returns, lengths, wins))
        rows.append({"condition": name, "label": label, "success_rate": round(sum(wins) / len(wins), 6),
                     "mean_steps": round(float(np.mean(lengths)), 3)})  # fmt: skip
    details = {"method": acting.config.method, "environment": env_id,
              "episodes_per_condition": config.episodes, "first_seed": FIRST_SEED, "results": rows}  # fmt: skip
    path = context.output_dir / "evaluation.json"
    overall = write_policy_report(path, config.policy_path, spec.label, conditions, details)
    metrics = {f"success_{r['condition']}": r["success_rate"] for r in rows} | overall
    views: list[dict[str, Any]] = [
        {"viewer": "chart", "title": "Success rate by condition", "x_label": "Condition", "y_label": "Success rate",
         "series": [{"name": "success rate", "points": [[i + 1, r["success_rate"]] for i, r in enumerate(rows)]}]},
        {"viewer": "table", "title": "Results by condition",
         "columns": ["condition", "success rate", "mean steps"],
         "rows": [[r["label"], r["success_rate"], r["mean_steps"]] for r in rows]},
    ]  # fmt: skip
    if replayed:
        views.append({"viewer": "episode", "title": replay_title[:120], "steps": replayed})
    return {
        "artifacts": {REPORT_KIND: str(path)},
        "summary": ", ".join(f"{r['label']}: {r['success_rate']:.0%}" for r in rows),
        "metrics": metrics,
        "views": views,
    }


def _save(picture: np.ndarray, out_dir: Path, name: str) -> str:
    path = out_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(picture, dtype=np.uint8)).save(path)
    return name


def stage() -> PluginStage:
    fields = [
        {"key": "conditions", "label": "Conditions", "type": "text", "default": "seen, positions, lighting, phrasings",
         "helperText": "Comma-separated: seen, positions (objects anywhere), lighting, phrasings (new wording)"},
        {"key": "episodes", "label": "Episodes per condition", "type": "number", "min": 1, "max": 500, "default": 20},
    ]  # fmt: skip
    advanced = [{"key": "replay", "label": "Keep a replay of a failure", "type": "boolean", "default": True}]
    return PluginStage(
        id="evaluate_robot_policy",
        name="Evaluate robot policy",
        config=EvaluateRobotPolicySettings,
        run=evaluate,
        fields=fields,
        advanced_fields=advanced,
        inputs=[StageInput("policy_path", robot_policy.KIND, True)],
        produces=[REPORT_KIND],
        color="#7c3aed",
        icon="plugins",
    )
