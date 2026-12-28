"""The "Evaluate policy" stage: a trained policy in its environment, over many seeds and several variations.

Seeds start at 100000, so the episodes differ from the ones it trained on (seeds from its own seed up), and the
variations can go beyond the one it trained with. Reported per variation: mean return, success rate (episodes the
environment ended, such as reaching the goal) and mean length. The Runs screen shows them as a chart and a table,
with a replay of an episode at the largest variation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, field_validator

from backend.core.engines.ml.environments import ENVIRONMENTS, make_environment
from backend.core.engines.ml.runtime.hooks import TrainingStopped
from backend.core.pipeline.engine.plugin_stages import PluginStage, StageContext, StageInput
from modelwright_rl import policy

FIRST_SEED = 100_000
REPLAY_FRAMES = 200
REPORT = "report"  # the artifact kind of the evaluation report
MAX_VARIATIONS = 10


class EvaluatePolicySettings(BaseModel):
    policy_path: str = ""  # filled from the "Train policy" step before it
    variations: str = Field("0, 0.5, 1", max_length=200, description="comma-separated, each from 0 to 1")
    episodes: int = Field(20, ge=1, le=1000, description="episodes per variation")
    replay: bool = True

    @field_validator("variations")
    @classmethod
    def _variations(cls, value: str) -> str:
        parts = [p.strip() for p in value.split(",") if p.strip()]
        try:
            numbers = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError("variations must be numbers separated by commas") from exc
        if not numbers or len(numbers) > MAX_VARIATIONS or any(not 0 <= v <= 1 for v in numbers):
            raise ValueError(f"give 1 to {MAX_VARIATIONS} variations, each from 0 to 1")
        return ", ".join(f"{v:g}" for v in numbers)

    def variation_list(self) -> list[float]:
        return [float(p) for p in self.variations.split(",")]


def evaluate(config: EvaluatePolicySettings, context: StageContext) -> dict[str, Any]:
    if not config.policy_path:
        raise ValueError("no policy to evaluate: connect a Train policy step before this one")
    acting = policy.Policy(Path(config.policy_path))
    env_id = acting.spec["environment"]
    spec = ENVIRONMENTS.get(env_id)
    base = dict(acting.spec.get("options") or {})
    variations = config.variation_list()
    known = set(spec.options_model.model_fields) if spec.options_model else set()
    rows: list[dict[str, Any]] = []
    replayed: list[dict[str, Any]] = []
    total_runs = len(variations) * config.episodes
    for vi, variation in enumerate(variations):
        options = {**base, **({"variation": variation} if "variation" in known else {})}
        returns, lengths, finished = [], [], []
        for e in range(config.episodes):
            while (state := context.hooks.control()) == "paused":
                time.sleep(0.5)
            if state == "stopped":
                raise TrainingStopped("stopped while evaluating a policy")
            env: Any = make_environment(env_id, options)
            observation, _ = env.reset(seed=FIRST_SEED + e)
            replay = config.replay and vi == len(variations) - 1 and e == 0 and hasattr(env, "render")
            total, steps, done = 0.0, 0, False
            for t in range(spec.max_episode_steps):
                action = acting.act(observation)
                frame = _frame(env, context.output_dir, t) if replay and t < REPLAY_FRAMES else None
                observation, reward, terminated, truncated, _ = env.step(action)
                total, steps = total + float(reward), t + 1
                if frame:
                    shown = action if isinstance(action, list) else float(action)
                    replayed.append({"frame": frame, "action": shown, "reward": float(reward)})
                if terminated or truncated:
                    done = bool(terminated)
                    break
            returns.append(total)
            lengths.append(steps)
            finished.append(done)
            run = vi * config.episodes + e + 1
            context.hooks.report(100 * run / total_runs, f"Variation {variation:g}: episode {e + 1}", {})
        rows.append({
            "variation": variation,
            "mean_return": round(float(np.mean(returns)), 6),
            "std_return": round(float(np.std(returns)), 6),
            "success_rate": round(sum(finished) / len(finished), 6),
            "mean_length": round(float(np.mean(lengths)), 3),
        })  # fmt: skip
    report = {
        "policy": config.policy_path,
        "algorithm": acting.spec.get("algorithm"),
        "environment": env_id,
        "trained_options": base,
        "episodes_per_variation": config.episodes,
        "first_seed": FIRST_SEED,
        "results": rows,
    }
    context.output_dir.mkdir(parents=True, exist_ok=True)
    path = context.output_dir / "evaluation.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    worst = min(rows, key=lambda r: r["mean_return"])
    metrics = {
        "mean_return": round(float(np.mean([r["mean_return"] for r in rows])), 6),
        "success_rate": round(float(np.mean([r["success_rate"] for r in rows])), 6),
        "worst_variation": worst["variation"],
        "worst_mean_return": worst["mean_return"],
    }
    return {
        "artifacts": {REPORT: str(path)},
        "summary": f"{spec.label}: mean return {metrics['mean_return']:.3f}, success {metrics['success_rate']:.0%} over "
        f"{len(rows)} variations x {config.episodes} episodes",
        "metrics": metrics,
        "views": _views(rows, replayed, variations),
    }


def _frame(env: Any, out_dir: Path, t: int) -> str:
    path = out_dir / "replay" / f"{t}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(env.render(), dtype=np.uint8)).save(path)
    return str(path.relative_to(out_dir))


def _views(rows: list[dict[str, Any]], replayed: list[dict[str, Any]], variations: list[float]) -> list[dict[str, Any]]:
    views: list[dict[str, Any]] = [
        {
            "viewer": "chart",
            "title": "Return and success by variation",
            "x_label": "Variation",
            "y_label": "Value",
            "series": [
                {"name": "mean return", "points": [[r["variation"], r["mean_return"]] for r in rows]},
                {"name": "success rate", "points": [[r["variation"], r["success_rate"]] for r in rows]},
            ],
        },
        {
            "viewer": "table",
            "title": "Results per variation",
            "columns": ["variation", "mean return", "spread", "success rate", "mean steps"],
            "rows": [
                [r["variation"], r["mean_return"], r["std_return"], r["success_rate"], r["mean_length"]] for r in rows
            ],
        },
    ]
    if replayed:
        views.append({"viewer": "episode", "title": f"An episode at variation {variations[-1]:g}", "steps": replayed})
    return views


def stage() -> PluginStage:
    fields = [
        {"key": "variations", "label": "Variations", "type": "text", "default": "0, 0.5, 1",
         "helperText": "Comma-separated, 0 to 1: values beyond the one it trained with test how well it carries over"},
        {"key": "episodes", "label": "Episodes per variation", "type": "number", "min": 1, "max": 1000, "default": 20},
    ]  # fmt: skip
    advanced = [{"key": "replay", "label": "Keep a replay", "type": "boolean", "default": True}]
    return PluginStage(
        id="evaluate_policy",
        name="Evaluate policy",
        config=EvaluatePolicySettings,
        run=evaluate,
        fields=fields,
        advanced_fields=advanced,
        inputs=[StageInput("policy_path", policy.KIND, True)],
        produces=[REPORT],
        color="#0f766e",
        icon="plugins",
    )
