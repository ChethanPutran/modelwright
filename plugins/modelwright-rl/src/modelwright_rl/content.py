"""The plugin's ready pipelines and samples (kind ``content``), in the template gallery's "Agents" group.

Each runs on a CPU in minutes: the environments are small, and so are the policy graphs.
"""

from __future__ import annotations

from backend.core.features.samples.catalog import Sample
from backend.core.pipeline.engine.template_defs import TemplateDef, TemplateStepDef

AGENTS = "agents"
MODALITY_LABELS = {AGENTS: "Agents"}

ROVER = TemplateDef(
    id="rl_rover_driver",
    name="Rover driver",
    summary="Teach a rover to reach its target with PPO, then test it in wind.",
    description=(
        "Trains a policy with PPO to steer a rover to a target, then plays it on new seeds as the start, the target "
        "and the wind vary more and more."
    ),
    modality=AGENTS,
    tags=["reinforcement learning", "continuous control", "PPO"],
    chips=["Train", "Evaluate"],
    source="The rover world (built into the plugin)",
    estimate="Under a minute on a CPU",
    steps=[
        TemplateStepDef(
            key="train",
            stage="train_policy",
            kind="train",
            config={"environment": "rover", "algorithm": "ppo", "steps": 20000},
        ),
        TemplateStepDef(
            key="evaluate", stage="evaluate_policy", kind="eval", config={"variations": "0, 0.5, 1", "episodes": 20}
        ),
    ],
)

GRID = TemplateDef(
    id="rl_grid_escape",
    name="Grid escape",
    summary="Learn the way out of a gridworld with DQN, then meet walls it never saw.",
    description=(
        "Trains a DQN policy on an open gridworld, then measures how it does when walls and slippery floors appear."
    ),
    modality=AGENTS,
    tags=["reinforcement learning", "DQN", "generalization"],
    chips=["Train", "Evaluate"],
    source="The gridworld (built into the plugin)",
    estimate="Under a minute on a CPU",
    steps=[
        TemplateStepDef(
            key="train",
            stage="train_policy",
            kind="train",
            config={"environment": "gridworld", "algorithm": "dqn", "steps": 5000},
        ),
        TemplateStepDef(
            key="evaluate",
            stage="evaluate_policy",
            kind="eval",
            config={"variations": "0, 0.25, 0.5, 1", "episodes": 20},
        ),
    ],
)

CLONE = TemplateDef(
    id="rl_copy_the_expert",
    name="Copy the expert",
    summary="Record an expert's episodes, learn a policy from them offline, and test it.",
    description=(
        "Records the episodes of the gridworld's scripted expert, learns a policy from them by behaviour cloning "
        "(no environment while learning), and evaluates it like a policy trained by trial and error."
    ),
    modality=AGENTS,
    tags=["reinforcement learning", "offline", "behaviour cloning"],
    chips=["Record", "Learn", "Evaluate"],
    source="Episodes of a scripted expert in the gridworld",
    estimate="Under a minute on a CPU",
    steps=[
        TemplateStepDef(
            key="record",
            stage="record_episodes",
            kind="data",
            config={"environment": "gridworld", "policy": "scripted", "episodes": 100, "variation": 0.3},
        ),
        TemplateStepDef(key="learn", stage="learn_from_episodes", kind="train", config={"epochs": 30}),
        TemplateStepDef(
            key="evaluate", stage="evaluate_policy", kind="eval", config={"variations": "0, 0.3, 0.6", "episodes": 20}
        ),
    ],
)

PIPELINE_TEMPLATES = (ROVER, GRID, CLONE)


def _sample(template: TemplateDef, title: str, data: str) -> Sample:
    return Sample(
        id=f"{template.id}_sample",
        title=title,
        modality=AGENTS,
        modality_label=MODALITY_LABELS[AGENTS],
        description=template.description,
        data_summary=data,
        estimate=template.estimate or "",
        pipeline_template_id=template.id,
        generate=None,  # the pipeline makes its own data: it runs the environment
    )


SAMPLES = (
    _sample(ROVER, "Rover driver", "No dataset: the policy learns by driving in the rover world"),
    _sample(GRID, "Grid escape", "No dataset: the policy learns by walking the gridworld"),
    _sample(CLONE, "Copy the expert", "100 episodes the pipeline records from a scripted expert"),
)
