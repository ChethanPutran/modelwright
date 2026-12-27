"""The guided project "Storm watch": a small video Transformer tells from radar clips whether a storm grows or fades. The
platform prepares the clips and the model graph; sampling frames, training and judging the model are the user's."""

from __future__ import annotations

from typing import Any

from backend.core.features.samples import data_storms
from backend.core.features.samples.catalog import Guide, Sample
from backend.core.features.samples.catalog import instruction as _do

STORMS = len(data_storms.STORM_CLASSES) * data_storms.STORMS_PER_CLASS

SAMPLE = Sample(
    id="storm_watch",
    title="Storm watch",
    modality="video",
    modality_label="Video",
    description="Tell from a radar clip whether a storm grows or fades.",
    data_summary=f"{STORMS} simulated radar clips",
    estimate="about 10 minutes",
    pipeline_template_id="video_classifier",
    generate=data_storms.storms_zip,
    settings={
        "featurize": {"modality": "video", "dataset_path": "{dataset}", "frames_per_clip": 8, "frame_size": 32},
        "training": {
            "modality": "video",
            "model_type": "graph",
            "model_graph": "{graph}",
            "graph_task": "classification",
            "dataset_path": "@stage:featurize:data",
            "num_epochs": 15,
            "max_steps": 0,
            "batch_size": "16",
            "learning_rate": 1e-3,
            "early_stopping_patience": 0,
        },
        "evaluation": {"model_path": "@stage:training:model", "dataset_path": "@stage:featurize:data"},
    },
    graph_template="video_transformer",
    num_classes=len(data_storms.STORM_CLASSES),
)

STORY: list[dict[str, Any]] = [
    {
        "title": "A storm is coming",
        "text": "Rain radar shows where it pours right now. People on a campsite or a small boat need to know one thing "
        "more: will this storm get worse?",
        "picture": "storm_radar",
    },
    {
        "title": "The problem",
        "text": "Look at one radar picture. The storm on it may be growing or dying down, and nothing in the picture tells "
        "you which. You have to see what came before and after.",
        "picture": "storm_radar",
    },
    {
        "title": "The idea: cut the clip into cubes",
        "text": "Put the frames of a clip behind each other and cut the block into small cubes. Each cube holds a piece of "
        "the sky over a short time. The model compares all cubes and finds out what changes.",
        "picture": "clip_to_cubes",
    },
    {
        "title": "You will build that model",
        "text": f"You get a new project with {STORMS} simulated radar clips and a small video Transformer. Real storms are "
        "harder to read than these, so it is no replacement for a weather warning.",
        "picture": None,
    },
]

_FORM = [
    _do("Open the filled-in form with the button below."),
    _do("Scroll to the end of the form and click Add to Pipeline.", "Add to Pipeline"),
]

STEPS: list[dict[str, Any]] = [
    {
        "title": "Meet the storms",
        "text": "Every clip shows a few hours of radar in fast motion. Red is the heaviest rain.",
        "how": [
            _do("Open Preview and look at some clips of both classes.", "Preview"),
            _do("Could you still tell the classes apart if you saw only one picture of each clip?"),
        ],
        "page": "datasets",
    },
    {
        "title": "Meet the model",
        "text": "It reads 8 frames of a clip at once, as one block of space and time.",
        "how": [
            _do("Click the first block, Conv3d. It cuts the clip into cubes of 8 by 8 pixels and 2 frames."),
            _do("Find the learned positions. Without them the model could not know which cube came first."),
            _do("Click a Transformer block. Here every cube looks at all the others."),
        ],
        "page": "studio",
        "object": "graph",
    },
    {
        "title": "Turn clips into frames",
        "text": "Video files are packed tightly. This stage unpacks each clip and keeps 8 frames, evenly spread over it.",
        "how": _FORM,
        "page": "scratch-canvas",
        "stage": "featurize",
        "stage_label": "Open the frames form",
        "done_when": "featurize_added",
    },
    {
        "title": "Teach it: add training",
        "text": "The model looks at the frames of a clip, guesses growing or fading, and is corrected.",
        "how": _FORM,
        "page": "scratch-canvas",
        "stage": "training",
        "stage_label": "Open the training form",
        "done_when": "training_added",
    },
    {
        "title": "Test it: add evaluation",
        "text": "This stage shows it storms that it did not see in training. Whole clips are held back, not single frames.",
        "how": _FORM,
        "page": "scratch-canvas",
        "stage": "evaluation",
        "stage_label": "Open the evaluation form",
        "done_when": "evaluation_added",
    },
    {
        "title": "Start the watch",
        "text": "Your pipeline is complete: frames, train, test.",
        "how": [_do("Click Run.", "Run")],
        "page": "scratch-canvas",
        "done_when": "run_started",
    },
    {
        "title": "Watch it learn",
        "text": "This takes about a minute. At first the model only guesses. Then it finds out that the order matters.",
        "how": [
            _do("Pick your run in the list and switch the chart to Accuracy.", "Accuracy"),
            _do("Look for the jump. Before it, about half of the answers are right, as if you tossed a coin."),
        ],
        "page": "runs",
        "done_when": "run_finished",
    },
    {
        "title": "Would you sound the alarm?",
        "text": "This is the report on storms the model was not trained on.",
        "how": [
            _do("Click the row to open the report."),
            _do("Find the storms it got wrong in the confusion matrix, if there are any."),
            _do("Which mistake is worse: a false alarm, or a growing storm that it misses?"),
        ],
        "page": "evaluation",
    },
]

FINISH: dict[str, str] = {
    "title": "You taught a model to see change",
    "text": "The same model can tell other movements apart: a wave from a nod, or a machine that runs smoothly from one that "
    "shakes. Put your clips in one folder per class, zip them, upload the zip under Datasets and train again.",
}

GUIDE = Guide(sample=SAMPLE, picture="storm_radar", story=STORY, steps=STEPS, finish=FINISH)
