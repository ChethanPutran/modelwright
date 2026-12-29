"""The plugin's ready pipelines, samples and guided project (kind ``content``), in the template gallery's "Robots"
group.

Every pipeline records its own demonstrations from the simulated arm, so none needs a dataset. All but SmolVLA's run on a
CPU in a few minutes and need no download: the pictures are 32 pixels square and the networks small. "Fine-tune SmolVLA"
downloads a pretrained model and is meant for a GPU, so it has no sample project.
"""

from __future__ import annotations

from typing import Any

from backend.core.features.samples.catalog import Guide, Sample
from backend.core.features.samples.catalog import instruction as _do
from backend.core.pipeline.engine.template_defs import TemplateDef, TemplateStepDef

ROBOTS = "robots"
MODALITY_LABELS = {ROBOTS: "Robots"}
RECORD = {"environment": "block_pusher", "policy": "scripted", "episodes": 100, "image_size": 32, "action_noise": 0.3}
EVALUATE = {"conditions": "seen, positions, lighting, phrasings", "episodes": 20}


def _template(id_: str, name: str, summary: str, description: str, method: str, tags: list[str], estimate: str,
              epochs: int = 30) -> TemplateDef:  # fmt: skip
    return TemplateDef(
        id=id_,
        name=name,
        summary=summary,
        description=description,
        modality=ROBOTS,
        tags=["robot learning", "imitation learning", *tags],
        chips=["Record", "Learn", "Evaluate"],
        source="Demonstrations of the simulated arm's scripted controller (built into the plugin)",
        estimate=estimate,
        steps=[
            TemplateStepDef(key="record", stage="record_demonstrations", kind="data", config=dict(RECORD)),
            TemplateStepDef(
                key="learn",
                stage="learn_from_demonstrations",
                kind="train",
                config={"method": method, "epochs": epochs},
            ),
            TemplateStepDef(key="evaluate", stage="evaluate_robot_policy", kind="eval", config=dict(EVALUATE)),
        ],
    )


PUSH = _template(
    "robot_push_the_block",
    "Push the block",
    "Show an arm how to push a block to a circle, let it copy, and test it somewhere new.",
    "Records 100 demonstrations of the arm pushing the named block to the named circle, from its two cameras, learns "
    "a policy from them by behaviour cloning, and evaluates it from new starts, in changed light and with "
    "instructions worded in new ways.",
    "bc",
    ["behaviour cloning", "cameras"],
    "About 2 minutes on a CPU",
)
CHUNKS = _template(
    "robot_action_chunks",
    "Action chunks (ACT)",
    "A transformer that plans the next eight moves at a time, as ACT does.",
    "Learns from the same kind of demonstrations with action chunking: a transformer reads the cameras' pictures as "
    "tokens and predicts the next eight actions, of which the arm carries out four before it looks again.",
    "act",
    ["ACT", "transformers", "action chunking"],
    "About 4 minutes on a CPU",
)
DIFFUSION = _template(
    "robot_diffusion_policy",
    "Diffusion Policy",
    "Actions drawn out of noise, as an image diffusion model draws a picture.",
    "Learns a Diffusion Policy: a network learns to remove noise from chunks of the demonstrated actions, and the arm "
    "acts by denoising a chunk of pure noise in ten steps, guided by what it sees.",
    "diffusion",
    ["Diffusion Policy", "diffusion"],
    "About 2 minutes on a CPU",
)
VLA = _template(
    "robot_vision_language_action",
    "Vision, language, action",
    "A small VLA: one transformer reads the pictures, the words and the arm, and acts.",
    "Learns a small vision-language-action model of our own: picture patches, the instruction's words in order and "
    "the arm's state are tokens of one transformer, which predicts chunks of actions. The evaluation shows what "
    "happens when the instruction is worded in a way it never heard.",
    "vla",
    ["VLA", "transformers", "language"],
    "About 5 minutes on a CPU",
)

SMOLVLA = TemplateDef(
    id="robot_finetune_smolvla",
    name="Fine-tune SmolVLA",
    summary="A published vision-language-action model learns your robot from its demonstrations.",
    description="Records 100 demonstrations of the arm and fine-tunes SmolVLA on them: the half that sees and reads "
    "stays as published, the half that acts learns this arm. Downloads about 1 GB once, and needs a GPU to finish in "
    "minutes.",
    modality=ROBOTS,
    tags=["robot learning", "imitation learning", "VLA", "SmolVLA", "fine-tuning", "GPU"],
    chips=["Record", "Fine-tune", "Evaluate"],
    source="Demonstrations of the simulated arm's scripted controller; weights lerobot/smolvla_base (Apache 2.0)",
    estimate="About 25 minutes on a GPU",
    steps=[
        TemplateStepDef(
            key="record", stage="record_demonstrations", kind="data", config={**RECORD, "image_size": 64}
        ),
        TemplateStepDef(key="learn", stage="finetune_smolvla", kind="train", config={"steps": 8000}),
        TemplateStepDef(key="evaluate", stage="evaluate_robot_policy", kind="eval", config=dict(EVALUATE)),
    ],
)

WORLD = TemplateDef(
    id="robot_world_model",
    name="Imagine, then act",
    summary="The arm learns what its actions lead to, and plans by imagining.",
    description="Records 100 demonstrations with a lot of noise on the arm's moves, so it sees what goes wrong too, and "
    "learns a world model from them: what each action does to the blocks, the reward and the cameras' pictures. To act, "
    "the arm imagines hundreds of short futures and starts the best. The run shows a film of what happened next to what "
    "the model expected.",
    modality=ROBOTS,
    tags=["robot learning", "world model", "planning", "model-based"],
    chips=["Record", "Imagine", "Evaluate"],
    source="Demonstrations of the simulated arm's scripted controller (built into the plugin)",
    estimate="About 10 minutes on a CPU",
    steps=[
        TemplateStepDef(key="record", stage="record_demonstrations", kind="data", config={**RECORD, "action_noise": 0.8}),
        TemplateStepDef(key="learn", stage="learn_world_model", kind="train", config={"epochs": 15}),
        TemplateStepDef(key="evaluate", stage="evaluate_robot_policy", kind="eval", config=dict(EVALUATE)),
    ],
)

ON_A_CPU = (PUSH, CHUNKS, DIFFUSION, VLA, WORLD)
PIPELINE_TEMPLATES = (*ON_A_CPU, SMOLVLA)


def _sample(template: TemplateDef) -> Sample:
    return Sample(
        id=f"{template.id}_sample",
        title=template.name,
        modality=ROBOTS,
        modality_label=MODALITY_LABELS[ROBOTS],
        description=template.description,
        data_summary="100 demonstrations the pipeline records from the simulated arm, with two cameras",
        estimate=template.estimate or "",
        pipeline_template_id=template.id,
        generate=None,  # the pipeline records its own demonstrations
    )


SAMPLES = tuple(_sample(t) for t in ON_A_CPU)


# The guided project "Robot apprentice": the user adds the three stages, runs them and finds what the arm cannot do.
APPRENTICE = Sample(
    id="robot_apprentice",
    title="Robot apprentice",
    modality=ROBOTS,
    modality_label=MODALITY_LABELS[ROBOTS],
    description="Teach a robot arm to push blocks by showing it how, then test it in a room it has never seen.",
    data_summary="No dataset: the pipeline records the demonstrations",
    estimate="about 5 minutes",
    pipeline_template_id=PUSH.id,
    generate=None,
    settings={
        "record_demonstrations": dict(RECORD),
        "learn_from_demonstrations": {"method": "bc", "epochs": 30},
        "evaluate_robot_policy": dict(EVALUATE),
    },
)

STORY: list[dict[str, Any]] = [
    {
        "title": "A new arm in the workshop",
        "text": "A workshop has a new robot arm. Its job: push the block someone names to the circle someone names. "
        "It has two cameras, one above the table and one at its wrist, and it understands a short sentence.",
        "picture": "arm_and_block",
    },
    {
        "title": "The problem",
        "text": "Writing a program for every place the blocks might lie, in every light, is hopeless. Teaching it by "
        "trial and error would take thousands of clumsy tries.",
        "picture": "arm_and_block",
    },
    {
        "title": "The idea: show it",
        "text": "Show the arm how, a hundred times, and let it copy what it saw. Each demonstration is a list of what "
        "the cameras saw and what the arm did next. This is imitation learning.",
        "picture": "show_and_copy",
    },
    {
        "title": "You will train that apprentice",
        "text": "You get a new project. You will record the demonstrations, teach the arm from them, and find out "
        "what it does when the blocks lie elsewhere, the light changes, or the instruction comes in new words.",
        "picture": None,
    },
]

STEPS: list[dict[str, Any]] = [
    {
        "title": "Show it: add Record demonstrations",
        "text": "A scripted controller that knows where everything is pushes the blocks 100 times while both cameras "
        "record. It carries out its moves with a little noise, so the demonstrations also show how to recover.",
        "how": [
            _do("Open the filled-in form with the button below."),
            _do("Scroll to the end of the form and click Add to Pipeline.", "Add to Pipeline"),
        ],
        "page": "scratch-canvas",
        "stage": "record_demonstrations",
        "stage_label": "Open the Record demonstrations form",
        "done_when": "stage_added",
    },
    {
        "title": "Teach it: add Learn from demonstrations",
        "text": "Behaviour cloning: a small network learns to do what the demonstrator did, from what the cameras saw, "
        "the arm's joints and the instruction.",
        "how": [
            _do("Open the filled-in form with the button below."),
            _do("Scroll to the end of the form and click Add to Pipeline.", "Add to Pipeline"),
        ],
        "page": "scratch-canvas",
        "stage": "learn_from_demonstrations",
        "stage_label": "Open the Learn from demonstrations form",
        "done_when": "stage_added",
    },
    {
        "title": "Test it: add Evaluate robot policy",
        "text": "This stage lets the arm work alone from starts it never saw, under four conditions: as in the "
        "demonstrations, with the objects anywhere, in changed light, and with new wording.",
        "how": [
            _do("Open the filled-in form with the button below."),
            _do("Scroll to the end of the form and click Add to Pipeline.", "Add to Pipeline"),
        ],
        "page": "scratch-canvas",
        "stage": "evaluate_robot_policy",
        "stage_label": "Open the Evaluate robot policy form",
        "done_when": "stage_added",
    },
    {
        "title": "Let it learn",
        "text": "Your pipeline is complete: show, teach, test.",
        "how": [_do("Click Run.", "Run")],
        "page": "scratch-canvas",
        "done_when": "run_started",
    },
    {
        "title": "Watch the lessons",
        "text": "This takes a few minutes. Recording is quick; learning takes longest.",
        "how": [
            _do(
                "Pick your run in the list and open the step Record demonstrations: look at the pictures from the "
                "two cameras."
            ),
            _do("Open Learn from demonstrations and find the chart Loss per epoch. Does it level off?"),
        ],
        "page": "runs",
        "done_when": "run_finished",
    },
    {
        "title": "In a room it never saw",
        "text": "The arm only saw the conditions of its demonstrations. Now look at how it does elsewhere.",
        "how": [
            _do("Open the step Evaluate robot policy and find the table Results by condition."),
            _do("Which condition costs the most? Which costs nothing?"),
            _do("Step through the replay at the bottom. Where does the arm go wrong?"),
        ],
        "page": "runs",
    },
]

FINISH: dict[str, str] = {
    "title": "You trained a robot apprentice",
    "text": "It copied what it was shown. Now see why the demonstrations were a little clumsy: set Noise on "
    "carried-out actions to 0 in Record demonstrations and run again. Shown only perfect moves, the apprentice never "
    "learns how to recover from its own small mistakes, and it fails far more often.",
}

GUIDES = (Guide(sample=APPRENTICE, picture="arm_and_block", story=STORY, steps=STEPS, finish=FINISH),)
