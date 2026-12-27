"""The guided project: the user is told a problem and then builds its solution step by step, with the app's real screens
and buttons. The platform prepares only the data and the model graph; the stages, the run and the look at the result are
the user's.

A step may open a ``page`` (an id of ``frontend/src/navigation/sections.js``; ``object`` opens one thing on it), offer to
fill in the form of a ``stage``, and wait until something happened (``done_when``) before the next step."""

from __future__ import annotations

from typing import Any

from backend.core.features.samples import data
from backend.core.features.samples.catalog import Sample

SAMPLE = Sample(
    id="hidden_planets",
    title="Hidden planets",
    modality="vision",
    modality_label="Images",
    description="Find planets around other stars by the dips they make in starlight.",
    data_summary=f"{len(data.STAR_CLASSES) * data.STARS_PER_CLASS} simulated stars",
    estimate="about 5 minutes",
    pipeline_template_id="image_classifier",
    generate=data.starlight_zip,
    settings={
        "training": {
            "modality": "image",
            "model_type": "graph",
            "model_graph": "{graph}",
            "graph_task": "classification",
            "dataset_path": "{dataset}",
            "num_epochs": 6,
        },
        # The Train stage the user added: the UI puts that stage's id in place of its type.
        "evaluation": {"model_path": "@stage:training:model", "dataset_path": "{dataset}"},
    },
    graph_template="small_resnet_cnn",
)


def _do(text: str, *controls: str) -> dict[str, Any]:
    return {"text": text, "controls": list(controls)}


STORY: list[dict[str, Any]] = [
    {
        "title": "Is there another world out there?",
        "text": "Most planets around other stars are far too faint and too far away to photograph. So how do "
        "astronomers know of thousands of them?",
        "picture": "night_sky",
    },
    {
        "title": "The clue: a star that blinks",
        "text": "When a planet passes in front of its star, it blocks a little of the light. A planet the size of "
        "Jupiter hides only about 1% of a star like the Sun, but the dip gives it away.",
        "picture": "transit",
    },
    {
        "title": "The problem",
        "text": "NASA's Kepler telescope watched more than 150,000 stars. Stars also flicker and wobble by themselves, "
        "and nobody can check that many by eye. A model can, once it has learned what a planet's dip looks like.",
        "picture": "many_stars",
    },
    {
        "title": "You will build that model",
        "text": f"You get a new project with {len(data.STAR_CLASSES) * data.STARS_PER_CLASS} simulated stars, half of "
        "them with a planet. You will look at the data, train a model, and find out how many planets it catches.",
        "picture": None,
    },
]

STEPS: list[dict[str, Any]] = [
    {
        "title": "Meet your stars",
        "text": "Each picture is one star: time runs from left to right, and higher dots mean more light. The stars are "
        "sorted into two classes, planet and no_planet.",
        "how": [
            _do("Open Preview and look at a few pictures. Can you spot the dips by eye?", "Preview"),
            _do("Watch out for stars that only wobble. They are there to fool you, and the model."),
        ],
        "page": "datasets",
    },
    {
        "title": "Meet the model",
        "text": "This is a small neural network for pictures. A star goes in on one side, and two scores come out on the "
        "other: planet or no planet. Right now it knows nothing and would only guess.",
        "how": [
            _do("Follow the arrows from the input to the output."),
            _do("Click a block to see what it does. You don't have to change anything."),
        ],
        "page": "studio",
        "object": "graph",
    },
    {
        "title": "Teach it: add training",
        "text": "In training, the model guesses, is told the right answer, and adjusts itself a little. It goes through "
        "all its stars six times. We filled in the form for you: your stars and your model.",
        "how": [
            _do("Open the filled-in form with the button below."),
            _do("Scroll to the end of the form and click Add to Pipeline.", "Add to Pipeline"),
        ],
        "page": "scratch-canvas",
        "stage": "training",
        "stage_label": "Open the training form",
        "done_when": "training_added",
    },
    {
        "title": "Test it: add evaluation",
        "text": "A pupil who only repeats the homework has learned nothing. So the model is tested on stars it was not "
        "trained on. This stage reads the model that your training stage makes.",
        "how": [
            _do("Open the filled-in form with the button below."),
            _do("Scroll to the end of the form and click Add to Pipeline.", "Add to Pipeline"),
        ],
        "page": "scratch-canvas",
        "stage": "evaluation",
        "stage_label": "Open the evaluation form",
        "done_when": "evaluation_added",
    },
    {
        "title": "Start the search",
        "text": "Your pipeline is complete: train, then test. The arrow between the stages carries the model across.",
        "how": [_do("Click Run.", "Run")],
        "page": "scratch-canvas",
        "done_when": "run_started",
    },
    {
        "title": "Watch it learn",
        "text": "On most computers this takes less than a minute. While it trains, the loss, which measures how wrong the model is, "
        "should go down.",
        "how": [
            _do("Pick your run in the list and follow its steps."),
            _do("Make a guess: how many out of 100 stars will it get right?"),
        ],
        "page": "runs",
        "done_when": "run_finished",
    },
    {
        "title": "Did it find the planets?",
        "text": "This is the report of your model on stars it was not trained on.",
        "how": [
            _do("Click the row to open the report. Accuracy is the share of stars it got right. Was your guess close?"),
            _do("In the confusion matrix, look for planets it missed and for false alarms."),
            _do("Which would be worse for an astronomer: a missed planet or a false alarm?"),
        ],
        "page": "evaluation",
    },
]

FINISH: dict[str, str] = {
    "title": "You built a planet finder",
    "text": "The same steps work for any pictures you can sort into folders: leaves, X-rays, your own photos. Upload "
    "them under Datasets and train again. Or keep going with this project: train longer with a Recipe, or put the model "
    "online under Deployments.",
}


def guided_project() -> dict[str, Any]:
    """The guided project as the UI tells and draws it."""
    return {
        "id": SAMPLE.id,
        "title": SAMPLE.title,
        "description": SAMPLE.description,
        "estimate": SAMPLE.estimate,
        "story": STORY,
        "steps": STEPS,
        "finish": FINISH,
    }
