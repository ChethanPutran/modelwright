"""The plugin's ready pipelines, samples and guided project (kind ``content``), in the template gallery's "Agents"
group.

Each runs on a CPU in minutes: the environments are small, and so are the policy graphs.
"""

from __future__ import annotations

from typing import Any

from backend.core.features.samples.catalog import Guide, Sample
from backend.core.features.samples.catalog import instruction as _do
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
        "Records the episodes of the gridworld's scripted expert in an open grid, learns a policy from them by "
        "behaviour cloning (no environment while learning), and evaluates it in grids with walls it never saw."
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
            config={"environment": "gridworld", "policy": "scripted", "episodes": 100},
        ),
        TemplateStepDef(key="learn", stage="learn_from_episodes", kind="train", config={"epochs": 30}),
        TemplateStepDef(
            key="evaluate", stage="evaluate_policy", kind="eval", config={"variations": "0, 0.3, 0.6", "episodes": 20}
        ),
    ],
)

WANDERER = TemplateDef(
    id="rl_learn_from_a_wanderer",
    name="Learn from a wanderer",
    summary="Record a random walker, then learn the best way from its mistakes with CQL.",
    description=(
        "Records the episodes of a policy that walks at random, then learns from their rewards with conservative "
        "Q-learning, offline. It finds the shortest way, which copying the walker cannot."
    ),
    modality=AGENTS,
    tags=["reinforcement learning", "offline", "CQL"],
    chips=["Record", "Learn", "Evaluate"],
    source="Episodes of a random walker in the gridworld",
    estimate="Under a minute on a CPU",
    steps=[
        TemplateStepDef(
            key="record",
            stage="record_episodes",
            kind="data",
            config={"environment": "gridworld", "policy": "random", "episodes": 100, "max_steps": 100},
        ),
        TemplateStepDef(
            key="learn",
            stage="learn_from_episodes",
            kind="train",
            config={"method": "cql", "only_finished": False, "epochs": 30},
        ),
        TemplateStepDef(
            key="evaluate", stage="evaluate_policy", kind="eval", config={"variations": "0, 0.3", "episodes": 20}
        ),
    ],
)

PIPELINE_TEMPLATES = (ROVER, GRID, CLONE, WANDERER)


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
    _sample(WANDERER, "Learn from a wanderer", "100 episodes the pipeline records from a random walker"),
)


# The guided project "Rover rescue": the user adds the stages, runs them and finds where the rover fails.
RESCUE = Sample(
    id="rover_rescue",
    title="Rover rescue",
    modality=AGENTS,
    modality_label=MODALITY_LABELS[AGENTS],
    description="Teach a rover to drive to its charging pad by trial and error, then send it into the wind.",
    data_summary="No dataset: the rover learns by driving",
    estimate="about 5 minutes",
    pipeline_template_id=ROVER.id,
    generate=None,
    settings={
        "train_policy": {"environment": "rover", "algorithm": "ppo", "steps": 20000, "variation": 0.0},
        "evaluate_policy": {"variations": "0, 0.5, 1", "episodes": 20},
    },
)

STORY: list[dict[str, Any]] = [
    {
        "title": "A rover in the dust",
        "text": "A rover on a far planet must reach its charging pad before its battery runs out. Nobody can steer it "
        "from Earth: a signal takes minutes to arrive. It has to drive by itself.",
        "picture": "rover_target",
    },
    {
        "title": "The problem",
        "text": "Nobody can write down the right wheel speeds for every place the rover might start. And there is no "
        "dataset of correct answers to learn from.",
        "picture": "rover_target",
    },
    {
        "title": "The idea: learn from tries",
        "text": "Let the rover try. Each try earns a score, the reward: more for getting closer to the pad, the most for "
        "reaching it. Over thousands of tries it keeps what earned more. This is reinforcement learning.",
        "picture": "trial_and_error",
    },
    {
        "title": "You will teach that rover",
        "text": "You get a new project. You will add the stages that train the rover and test it, watch it learn, and "
        "find out what happens when the wind it never felt starts to blow.",
        "picture": None,
    },
]

STEPS: list[dict[str, Any]] = [
    {
        "title": "Teach it: add Train policy",
        "text": "PPO lets the rover drive, scores every try, and nudges its network toward what scored more. The network "
        "is a small Model Studio graph.",
        "how": [
            _do("Open the filled-in form with the button below."),
            _do("Scroll to the end of the form and click Add to Pipeline.", "Add to Pipeline"),
        ],
        "page": "scratch-canvas",
        "stage": "train_policy",
        "stage_label": "Open the Train policy form",
        "done_when": "stage_added",
    },
    {
        "title": "Test it: add Evaluate policy",
        "text": "This stage drives the trained rover from starts it never saw, with no wind (0), some wind (0.5) and "
        "strong wind (1).",
        "how": [
            _do("Open the filled-in form with the button below."),
            _do("Scroll to the end of the form and click Add to Pipeline.", "Add to Pipeline"),
        ],
        "page": "scratch-canvas",
        "stage": "evaluate_policy",
        "stage_label": "Open the Evaluate policy form",
        "done_when": "stage_added",
    },
    {
        "title": "Let it drive",
        "text": "Your pipeline is complete: learn, then test.",
        "how": [_do("Click Run.", "Run")],
        "page": "scratch-canvas",
        "done_when": "run_started",
    },
    {
        "title": "Watch it learn",
        "text": "This takes about a minute. At first the rover wanders and earns little; then the returns climb.",
        "how": [
            _do("Pick your run in the list and find the chart Return per training episode."),
            _do("Where does the line start to climb? And does it level off?"),
        ],
        "page": "runs",
        "done_when": "run_finished",
    },
    {
        "title": "Into the wind",
        "text": "The rover learned in calm air. Now look at how it does in wind it never felt.",
        "how": [
            _do("Open the step Evaluate policy and find the table Results per variation."),
            _do("Compare the success rate at 0 and at 1. How much does the wind cost?"),
            _do("Step through the replay at the bottom. Can you see the wind push it off course?"),
        ],
        "page": "runs",
    },
]

FINISH: dict[str, str] = {
    "title": "You taught a rover to drive itself",
    "text": "It learned in calm air, so the wind surprised it. Set Variation to 0.5 in Train policy and run again: a "
    "rover that felt some wind while it learned holds its course better in a storm.",
}

GUIDES = (Guide(sample=RESCUE, picture="rover_target", story=STORY, steps=STEPS, finish=FINISH),)
