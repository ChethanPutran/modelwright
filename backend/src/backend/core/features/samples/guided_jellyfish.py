"""The guided project "Deep-sea film": a video diffusion Transformer learns to turn noise into short films of jellyfish.
The platform prepares the clips and the model graph; training it and watching its films get better are the user's."""

from __future__ import annotations

from typing import Any

from backend.core.features.samples import data_jellyfish
from backend.core.features.samples.catalog import Guide, Sample
from backend.core.features.samples.catalog import instruction as _do

SAMPLE = Sample(
    id="deep_sea_film",
    title="Deep-sea film",
    modality="video",
    modality_label="Video",
    description="Teach a model to film jellyfish that do not exist, starting from noise.",
    data_summary=f"{data_jellyfish.JELLYFISH} short simulated clips",
    estimate="about 30 minutes",
    pipeline_template_id="image_generation",
    generate=data_jellyfish.jellyfish_zip,
    settings={
        "training": {
            "modality": "video",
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
    graph_template="video_dit",
    task_id="flow_matching",
)

STORY: list[dict[str, Any]] = [
    {
        "title": "A film nobody can shoot",
        "text": "A nature film needs a scene from the deep sea. Down there it is dark and cold, a submarine costs a fortune, "
        "and the jellyfish does not wait for the camera.",
        "picture": "jellyfish",
    },
    {
        "title": "The problem",
        "text": "A computer can already paint single pictures. But paint every picture on its own and the jellyfish changes "
        "its colour and jumps around. In a film the pictures have to fit together.",
        "picture": "jellyfish",
    },
    {
        "title": "The idea: make all pictures at once",
        "text": "Cut the whole clip into small cubes of space and time. Every cube looks at all the others while the noise "
        "is cleaned up, so the first picture knows what happens in the last one.",
        "picture": "noise_to_film",
    },
    {
        "title": "You will build that camera",
        "text": f"You get a new project with {data_jellyfish.JELLYFISH} tiny simulated clips and a small Transformer. The "
        "big video generators use the same idea, with longer films and very many more computers.",
        "picture": None,
    },
]

STEPS: list[dict[str, Any]] = [
    {
        "title": "Meet your jellyfish",
        "text": "Each clip shows one stroke: the bell squeezes, pushes the animal up, and opens again.",
        "how": [
            _do("Open Preview and watch a few clips.", "Preview"),
            _do("What has to stay the same from picture to picture, and what has to change?"),
        ],
        "page": "datasets",
    },
    {
        "title": "Meet the film maker",
        "text": "This Transformer works like one that paints pictures, but its tiles have a third side: time.",
        "how": [
            _do("Click the first block, Conv3d. It cuts the clip into cubes of 2 pictures by 4 x 4 pixels."),
            _do("Click one of the four DiT blocks. Here every cube looks at every other one, also at later ones."),
            _do("Unpatchify clip turns the cubes back into a clip. The last block blends their borders."),
        ],
        "page": "studio",
        "object": "graph",
    },
    {
        "title": "Teach it: add training",
        "text": "The method is flow matching: the model learns the straight way from noise to a clip.",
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
        "title": "Start filming",
        "text": "One stage is enough. No score can say whether a film is good, so you will be the judge.",
        "how": [_do("Click Run.", "Run")],
        "page": "scratch-canvas",
        "done_when": "run_started",
    },
    {
        "title": "Watch it learn to film",
        "text": "A film is eight pictures at once, so this takes a while. Five times during the training the model stops to "
        "make sixteen clips, always from the same noise.",
        "how": [
            _do("Pick your run in the list and wait for Generated pictures to appear below the loss."),
            _do("Follow one jellyfish. Does it keep its colour? Does its bell open and close?"),
            _do("Go through the steps above the pictures. What does the model learn first, the shape or the swimming?"),
        ],
        "page": "runs",
        "done_when": "run_finished",
    },
]

FINISH: dict[str, str] = {
    "title": "You trained a video generator",
    "text": "For your own films, upload a folder with a few hundred short clips of one thing under Datasets and train "
    "again. Or add a fifth DiT block in Model Studio, train both models and compare their films.",
}

GUIDE = Guide(sample=SAMPLE, picture="jellyfish", story=STORY, steps=STEPS, finish=FINISH)
