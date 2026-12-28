"""The guided project "Lights out": a small graph attention network finds the places without power after a storm. The
platform prepares the grids and the model graph; training it and finding what it cannot see are the user's."""

from __future__ import annotations

from typing import Any

from backend.core.features.samples import data_grids
from backend.core.features.samples.catalog import Guide, Sample
from backend.core.features.samples.catalog import instruction as _do

SAMPLE = Sample(
    id="lights_out",
    title="Lights out",
    modality="graph",
    modality_label="Graphs",
    description="Find the places without power after a storm, from the lines between them.",
    data_summary=f"{data_grids.GRIDS:,} simulated power grids",
    estimate="about 10 minutes",
    pipeline_template_id="graph_classifier",
    generate=data_grids.grids_jsonl,
    settings={
        "training": {
            "modality": "graph",
            "model_type": "graph",
            "model_graph": "{graph}",
            "graph_task": "records",
            "program_options": "target_field=light,input_map=adj:edges",
            "dataset_path": "{dataset}",
            "num_epochs": 10,
            "max_steps": 0,
            "batch_size": "32",
            "learning_rate": 3e-3,
            "early_stopping_patience": 0,
        },
        "evaluation": {"model_path": "@stage:training:model", "dataset_path": "{dataset}"},
    },
    graph_template="graph_node_classifier",
    num_classes=2,
)

STORY: list[dict[str, Any]] = [
    {
        "title": "The storm has passed",
        "text": "Poles are down and parts of the country are dark. The repair crews know which places are broken. But "
        "which of the others have lost their light as well?",
        "picture": "power_grid",
    },
    {
        "title": "The problem",
        "text": "A place can be in perfect order and still be dark, because the line to the power plant runs through a "
        "broken one. Looking at the place itself tells you nothing. You have to follow the lines.",
        "picture": "power_grid",
    },
    {
        "title": "The idea: let the places talk",
        "text": "In every round, each place listens to its neighbours and remembers what it heard. After one round it knows "
        "about its neighbours, after two about their neighbours too. News of the plant travels along the lines.",
        "picture": "messages",
    },
    {
        "title": "You will build that network",
        "text": f"You get a new project with {data_grids.GRIDS:,} simulated grids and a small graph network. The same idea "
        "finds new medicines, where the places are atoms, and predicts traffic jams, where they are crossings.",
        "picture": None,
    },
]

STEPS: list[dict[str, Any]] = [
    {
        "title": "Meet the grids",
        "text": "Every row is one grid. x has two numbers for each place: is it a power plant, and is it broken? edges "
        "lists the lines, and light is the answer for each place.",
        "how": [
            _do("Open Preview and look at a grid.", "Preview"),
            _do("Pick a place that is dark but not broken. Can you find the reason in edges?"),
        ],
        "page": "datasets",
    },
    {
        "title": "Meet the network",
        "text": "It has two inputs: x with the places and adj with the lines.",
        "how": [
            _do("Click a Graph attention block. Here each place listens to its neighbours and weighs what they say."),
            _do("Count the Graph attention blocks. That is how many lines away a place can hear."),
            _do("Remember that number. You will need it at the end."),
        ],
        "page": "studio",
        "object": "graph",
    },
    {
        "title": "Teach it: add training",
        "text": "The network answers light or dark for every place and is corrected where it is wrong.",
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
        "text": "This stage tests it on grids that it has never seen.",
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
        "title": "Let them talk",
        "text": "Your pipeline is complete: train, then test.",
        "how": [_do("Click Run.", "Run")],
        "page": "scratch-canvas",
        "done_when": "run_started",
    },
    {
        "title": "Watch it learn",
        "text": "This takes a minute or two. Calling every place that is not broken lit would be right about 8 times in 10.",
        "how": [
            _do("Pick your run in the list and switch the chart to Accuracy.", "Accuracy"),
            _do("Does it beat 0.8? And does it reach 1, or does it get stuck before?"),
        ],
        "page": "runs",
        "done_when": "run_finished",
    },
    {
        "title": "What can it not see?",
        "text": "It gets about 9 of 10 places right and then stops getting better. More training does not help.",
        "how": [
            _do("Click the row to open the report and look at the confusion matrix."),
            _do("Remember how many lines away a place can hear. What about a place that is five lines from the plant?"),
            _do("How would you change the network so that it hears from there?"),
        ],
        "page": "evaluation",
    },
]

FINISH: dict[str, str] = {
    "title": "You taught a network to follow the lines",
    "text": "It fails far from the plant because it listens only three times. Add three more rounds in Model Studio, save and "
    "run again: in our test that lifted it from 90 to 99 of 100 places.",
}

GUIDE = Guide(sample=SAMPLE, picture="power_grid", story=STORY, steps=STEPS, finish=FINISH)
