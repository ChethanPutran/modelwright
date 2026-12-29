"""The plugin's ready pipelines, samples and guided project (kind ``content``), in the template gallery's "Physics"
group. Every pipeline simulates its own data, so none needs a dataset or a download; each runs on a CPU in minutes."""

from __future__ import annotations

from typing import Any

from backend.core.features.samples.catalog import Guide, Sample
from backend.core.features.samples.catalog import instruction as _do
from backend.core.pipeline.engine.template_defs import TemplateDef, TemplateStepDef

PHYSICS = "physics"
MODALITY_LABELS = {PHYSICS: "Physics"}
PLATE_MEASURED = {"system": "heat_plate", "cases": 1, "noise": 0.05}
FIND_METAL = {"unknown": "alpha=0.2", "steps": 3000}


def _template(id_: str, name: str, summary: str, description: str, tags: list[str], estimate: str,
              steps: list[tuple[str, str, dict[str, Any]]]) -> TemplateDef:  # fmt: skip
    chips = {"simulate_physics": "Simulate", "evaluate_physics_model": "Evaluate"}
    kinds = {"simulate_physics": "data", "evaluate_physics_model": "eval"}
    return TemplateDef(
        id=id_,
        name=name,
        summary=summary,
        description=description,
        modality=PHYSICS,
        tags=["scientific machine learning", *tags],
        chips=[chips.get(stage, "Learn") for _, stage, _ in steps],
        source="Simulated by the plugin's own solvers",
        estimate=estimate,
        steps=[TemplateStepDef(key=k, stage=s, kind=kinds.get(s, "train"), config=c) for k, s, c in steps],
    )


HEAT = _template(
    "physics_heat_plate",
    "Heat flow in a plate",
    "A network that learns how heat spreads from the equation alone, without a single example.",
    "Trains a physics-informed network on the heat equation: at random points its own derivatives are put into the "
    "equation, and how far the equation is from holding is the loss. The evaluation compares its answer with a "
    "solver's.",
    ["physics-informed", "heat equation"],
    "About 2 minutes on a CPU",
    [("solve", "solve_equation", {"problem": "heat_plate"}), ("evaluate", "evaluate_physics_model", {})],
)
METAL = _template(
    "physics_mystery_metal",
    "Mystery metal",
    "Find out how well a plate conducts heat from noisy temperature readings.",
    "Simulates noisy temperature readings of a plate, then trains a physics-informed network that explains the "
    "readings and obeys the heat equation at once, with the plate's conductivity as one more thing to learn.",
    ["physics-informed", "inverse problem"],
    "About 2 minutes on a CPU",
    [("simulate", "simulate_physics", dict(PLATE_MEASURED)), ("solve", "solve_equation", dict(FIND_METAL)),
     ("evaluate", "evaluate_physics_model", {})],
)  # fmt: skip
OPERATOR = _template(
    "physics_neural_operator",
    "A learned simulator (FNO)",
    "Watch a solver at work, then predict any new start with a Fourier neural operator.",
    "Solves Burgers' equation, whose waves steepen into fronts, from 60 random starts and learns a Fourier neural "
    "operator from them: one network that carries any field a moment further. It is tested on new starts, three "
    "times further ahead than it learned, and on a finer grid than it ever saw.",
    ["neural operator", "FNO", "Burgers' equation"],
    "About 2 minutes on a CPU",
    [("simulate", "simulate_physics", {"system": "burgers", "cases": 60}),
     ("learn", "learn_operator", {"method": "fno", "epochs": 30}), ("evaluate", "evaluate_physics_model", {})],
)  # fmt: skip
SWING = _template(
    "physics_keep_the_energy",
    "A pendulum that keeps its energy",
    "A Hamiltonian network learns to swing and, unlike a plain network, never runs out of energy.",
    "Learns a pendulum's motion from recordings with a Hamiltonian network: it learns one number, the energy, and "
    "the motion follows from its slopes. The evaluation follows it three times longer than it learned.",
    ["Hamiltonian network", "dynamics"],
    "About 2 minutes on a CPU",
    [("simulate", "simulate_physics", {"system": "pendulum", "cases": 40, "snapshots": 101}),
     ("learn", "learn_dynamics", {"method": "hamiltonian"}), ("evaluate", "evaluate_physics_model", {})],
)  # fmt: skip
EQUATION = _template(
    "physics_find_the_equation",
    "Find the equation",
    "Noisy recordings of a pendulum in, its equation out, in a form you can read.",
    "Records a pendulum that slowly comes to rest, with measurement noise, and finds its equation with SINDy: among "
    "many possible terms it keeps the few that explain the movement.",
    ["SINDy", "dynamics", "equation discovery"],
    "A few seconds",
    [("simulate", "simulate_physics", {"system": "pendulum", "cases": 40, "snapshots": 101, "noise": 0.02,
                                       "coefficients": "damping=0.2"}),
     ("learn", "learn_dynamics", {"method": "sindy"}), ("evaluate", "evaluate_physics_model", {})],
)  # fmt: skip

PIPELINE_TEMPLATES = (HEAT, METAL, OPERATOR, SWING, EQUATION)


def _sample(template: TemplateDef) -> Sample:
    return Sample(
        id=f"{template.id}_sample",
        title=template.name,
        modality=PHYSICS,
        modality_label=MODALITY_LABELS[PHYSICS],
        description=template.description,
        data_summary="No dataset: the pipeline simulates what it needs",
        estimate=template.estimate or "",
        pipeline_template_id=template.id,
        generate=None,
    )


SAMPLES = tuple(_sample(t) for t in PIPELINE_TEMPLATES)


# The guided project "Mystery metal": the user adds the three stages and finds the metal from its cooling.
MYSTERY = Sample(
    id="mystery_metal",
    title="Mystery metal",
    modality=PHYSICS,
    modality_label=MODALITY_LABELS[PHYSICS],
    description="A plate of unknown metal cools down. Find out what it is with a network that knows the law of heat.",
    data_summary="No dataset: the pipeline simulates the readings",
    estimate="about 5 minutes",
    pipeline_template_id=METAL.id,
    generate=None,
    settings={
        "simulate_physics": dict(PLATE_MEASURED),
        "solve_equation": dict(FIND_METAL),
        "evaluate_physics_model": {},
    },
)

STORY: list[dict[str, Any]] = [
    {
        "title": "A plate without a label",
        "text": "In a storeroom lies a metal plate that lost its label. Metals differ in how fast heat spreads through "
        "them, so someone warms one spot of the plate and films it with a heat camera.",
        "picture": "hot_plate",
    },
    {
        "title": "The problem",
        "text": "The camera is noisy, and what it shows is temperatures, not the number you want: alpha, how fast heat "
        "spreads in this metal.",
        "picture": "hot_plate",
    },
    {
        "title": "The idea: a network that knows the law",
        "text": "The law of heat is an equation: a spot cools as fast as it is hotter than its surroundings, times "
        "alpha. A network learns the temperatures and has to obey the law at the same time. Alpha is one more number "
        "for it to learn, and only the right one lets both succeed.",
        "picture": "network_and_law",
    },
    {
        "title": "You will find the metal",
        "text": "You get a new project. You will film the plate, let the network search for alpha, and check its answer "
        "against the true one, which only the simulation knows.",
        "picture": None,
    },
]


def _add(title: str, text: str, stage: str, name: str) -> dict[str, Any]:
    return {
        "title": title,
        "text": text,
        "how": [
            _do("Open the filled-in form with the button below."),
            _do("Scroll to the end of the form and click Add to Pipeline.", "Add to Pipeline"),
        ],
        "page": "scratch-canvas",
        "stage": stage,
        "stage_label": f"Open the {name} form",
        "done_when": "stage_added",
    }


STEPS: list[dict[str, Any]] = [
    _add("Film the plate: add Simulate physics",
         "A small solver computes how the warm spot spreads, and noise is added as a real camera would.",
         "simulate_physics", "Simulate physics"),
    _add("Search for alpha: add Solve an equation",
         "The network starts from a wrong guess, alpha = 0.2, and learns the temperatures and alpha together.",
         "solve_equation", "Solve an equation"),
    _add("Check it: add Evaluate physics model",
         "This stage compares the temperatures with the solver's, checks how well the law holds, and shows the alpha it "
         "found next to the true one.",
         "evaluate_physics_model", "Evaluate physics model"),
    {
        "title": "Start the search",
        "text": "Your pipeline is complete: film, search, check.",
        "how": [_do("Click Run.", "Run")],
        "page": "scratch-canvas",
        "done_when": "run_started",
    },
    {
        "title": "Watch it close in",
        "text": "This takes a minute or two. Filming is quick; the search takes longest.",
        "how": [
            _do("Pick your run in the list and open the step Simulate physics: watch the warm spot spread and fade."),
            _do("Open Solve an equation and find the chart The coefficient alpha. Where does it settle?"),
        ],
        "page": "runs",
        "done_when": "run_finished",
    },
    {
        "title": "Which metal is it?",
        "text": "On this plate's scale copper would be about 0.117, aluminium 0.097, zinc 0.042 and iron 0.023. The nearest "
        "number names your metal.",
        "how": [
            _do("Open the step Evaluate physics model and find the table Coefficients it found."),
            _do("Compare the pictures of the model and the solver. Where are they furthest apart?"),
        ],
        "page": "runs",
    },
]  # fmt: skip

FINISH: dict[str, str] = {
    "title": "You found the metal",
    "text": "One noisy film and one law were enough. Now make it harder: raise the measurement noise in Simulate "
    "physics to 0.2 and run again. The temperatures become hard to read, yet alpha barely moves, because the law "
    "rules out almost everything the noise suggests.",
}

GUIDES = (Guide(sample=MYSTERY, picture="hot_plate", story=STORY, steps=STEPS, finish=FINISH),)
