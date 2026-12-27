"""The guided project "Galaxy painter": a flow-matching Transformer learns to turn noise into pictures of galaxies. The
platform prepares the pictures and the model graph; training it and watching its pictures get better are the user's."""

from __future__ import annotations

from typing import Any

from backend.core.features.samples import data_galaxies
from backend.core.features.samples.catalog import Guide, Sample
from backend.core.features.samples.catalog import instruction as _do

GALAXIES = len(data_galaxies.GALAXY_KINDS) * data_galaxies.GALAXIES_PER_KIND

SAMPLE = Sample(
    id="galaxy_painter",
    title="Galaxy painter",
    modality="vision",
    modality_label="Images",
    description="Teach a model to paint galaxies that do not exist, starting from noise.",
    data_summary=f"{GALAXIES} simulated galaxies",
    estimate="about 10 minutes",
    pipeline_template_id="image_generation",
    generate=data_galaxies.galaxies_zip,
    settings={
        "training": {
            "modality": "image",
            "model_type": "graph",
            "model_graph": "{graph}",
            "graph_task": "flow_matching",
            "dataset_path": "{dataset}",
            "num_epochs": 90,
            "max_steps": 0,
            "batch_size": "16",
            "learning_rate": 1e-3,
            "ema_decay": 0.995,
        },
    },
    graph_template="tiny_dit",
    task_id="diffusion",
)

STORY: list[dict[str, Any]] = [
    {
        "title": "More galaxies than anyone can count",
        "text": "New space telescopes photograph more than a billion galaxies. From tiny changes in their shapes, "
        "astronomers work out where the invisible dark matter is.",
        "picture": "galaxies",
    },
    {
        "title": "The problem",
        "text": "How do you know that the software measuring the shapes is right? You test it on galaxies whose shape you "
        "already know. For that, astronomers need very many pictures of galaxies that do not exist.",
        "picture": "galaxies",
    },
    {
        "title": "The idea: learn to clean up noise",
        "text": "Mix a picture with noise and teach a model which way leads back to the picture. Then give it nothing but "
        "noise. Step by step it moves towards something that looks like a galaxy, but one nobody has seen.",
        "picture": "noise_to_galaxy",
    },
    {
        "title": "You will build that painter",
        "text": f"You get a new project with {GALAXIES} simulated galaxies and a small Transformer. You will train it "
        "and watch its paintings change from noise into galaxies. The same idea is behind today's big image generators.",
        "picture": None,
    },
]

STEPS: list[dict[str, Any]] = [
    {
        "title": "Meet your galaxies",
        "text": "Each picture is one galaxy. Spirals have blue arms full of young stars; ellipticals are smooth and "
        "golden. The model only sees the pictures, never these names.",
        "how": [
            _do("Open Preview and look at a few of each kind.", "Preview"),
            _do("Remember what a spiral arm looks like. You will judge the paintings later."),
        ],
        "page": "datasets",
    },
    {
        "title": "Meet the painter",
        "text": "This is a small diffusion Transformer, the kind of model behind many image generators. It cuts the "
        "picture into patches and lets every patch look at all the others.",
        "how": [
            _do("Find the two inputs: x is the noisy picture and t says how noisy it still is."),
            _do("Click one of the four DiT blocks. This is where the patches look at each other: attention."),
            _do("The output has the shape of the picture. It says in which direction each pixel should change."),
        ],
        "page": "studio",
        "object": "graph",
    },
    {
        "title": "Teach it: add training",
        "text": "We filled in the form for you. The method is flow matching: the model learns the straight way from "
        "noise to a picture.",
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
        "title": "Start painting",
        "text": "One stage is enough: there is no right answer to test against. You will be the judge.",
        "how": [_do("Click Run.", "Run")],
        "page": "scratch-canvas",
        "done_when": "run_started",
    },
    {
        "title": "Watch it learn to paint",
        "text": "This takes about five minutes on a laptop. During the training the model stops five times to paint "
        "sixteen galaxies, always from the same noise, so you can compare.",
        "how": [
            _do("Pick your run in the list and wait for Generated pictures to appear below the loss."),
            _do("Go through the steps above the pictures. When do you see the first galaxy? And the first arm?"),
            _do("The loss soon stops falling much, while the pictures still get better. So always look at them."),
        ],
        "page": "runs",
        "done_when": "run_finished",
    },
]

FINISH: dict[str, str] = {
    "title": "You trained an image generator",
    "text": "It paints whatever you show it: upload a folder with a few hundred of your own small pictures under "
    "Datasets and train again. To see why the method matters, train once more with the method Diffusion (DDPM) and "
    "compare the pictures.",
}

GUIDE = Guide(sample=SAMPLE, picture="galaxies", story=STORY, steps=STEPS, finish=FINISH)
