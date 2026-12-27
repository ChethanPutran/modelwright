"""The guided project "Street eyes": an encoder-decoder Transformer looks at pictures of a street crossing and writes
what they show. The platform prepares the pictures and the model graph; training and judging it are the user's."""

from __future__ import annotations

from typing import Any

from backend.core.features.samples import data_street
from backend.core.features.samples.catalog import Guide, Sample
from backend.core.features.samples.catalog import instruction as _do

SAMPLE = Sample(
    id="street_eyes",
    title="Street eyes",
    modality="image_text",
    modality_label="Images and text",
    description="Teach a model to put a picture into words, for people who cannot see it.",
    data_summary=f"{data_street.STREET_PICTURES:,} simulated street pictures with captions",
    estimate="about 15 minutes",
    pipeline_template_id="image_captioning",
    generate=data_street.street_zip,
    settings={
        "training": {
            "modality": "image_text",
            "model_type": "graph",
            "model_graph": "{graph}",
            "graph_task": "seq2seq",
            "program_options": "target_field=caption",
            "dataset_path": "{dataset}",
            "num_epochs": 12,
            "max_steps": 0,
            "batch_size": "32",
            "learning_rate": 1e-3,
            "early_stopping_patience": 0,
        },
        "evaluation": {"model_path": "@stage:training:model", "dataset_path": "{dataset}"},
    },
    graph_template="image_captioner",
    task_id="image_captioning",
)

STORY: list[dict[str, Any]] = [
    {
        "title": "What is in front of me?",
        "text": "Millions of people cannot see a street, a sign or a photo from a friend. An app on their phone can look "
        "for them and say aloud what is there.",
        "picture": "street",
    },
    {
        "title": "The problem",
        "text": "Sorting pictures into classes is not enough here. “Car” leaves out what matters: is the light red, and "
        "where does the car come from? The model has to write a whole sentence.",
        "picture": "street",
    },
    {
        "title": "The idea: look while you write",
        "text": "Cut the picture into small tiles. One half of the model reads the tiles, the other half writes the "
        "sentence and looks back at the tiles it needs for the next letter.",
        "picture": "picture_to_words",
    },
    {
        "title": "You will build those eyes",
        "text": f"You get a new project with {data_street.STREET_PICTURES:,} drawn street pictures and a small "
        "Transformer. It learns to describe these drawings, not real streets: never cross a road because it says so.",
        "picture": None,
    },
]

STEPS: list[dict[str, Any]] = [
    {
        "title": "Meet the street",
        "text": "Every picture comes with a sentence that says what the traffic light, the road and the weather are like.",
        "how": [
            _do("Open Preview and look at a few pictures with their captions.", "Preview"),
            _do("How can you tell where a vehicle comes from? Look for its lamp."),
        ],
        "page": "datasets",
    },
    {
        "title": "Meet the eyes and the writer",
        "text": "On the left the picture is cut into 64 tiles and read by the encoder. On the right the decoder writes "
        "the sentence letter by letter.",
        "how": [
            _do("Find the two inputs: image is the picture, target_in is what has been written so far."),
            _do("Click Patch embedding on the left. It turns each tile into a list of numbers."),
            _do("Click a Transformer block in the right column. Its cross-attention looks back at the tiles."),
        ],
        "page": "studio",
        "object": "graph",
    },
    {
        "title": "Teach it: add training",
        "text": "The model sees a picture and guesses its caption, one letter at a time. Every wrong letter corrects it "
        "a little. We filled in the form for you.",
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
        "text": "Now it has to describe pictures it has never seen. This stage compares its sentences with the right ones.",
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
        "title": "Open its eyes",
        "text": "Your pipeline is complete: train, then test.",
        "how": [_do("Click Run.", "Run")],
        "page": "scratch-canvas",
        "done_when": "run_started",
    },
    {
        "title": "Watch it learn to see",
        "text": "This takes about ten minutes on a laptop. First it learns to write like the captions, and only then to "
        "look at the picture.",
        "how": [
            _do("Pick your run in the list and watch the loss fall."),
            _do("Make a guess: what is hardest to see, the light, the vehicle or the weather?"),
        ],
        "page": "runs",
        "done_when": "run_finished",
    },
    {
        "title": "Would you trust these eyes?",
        "text": "This is the report on pictures the model was not trained on.",
        "how": [
            _do("Click the row to open the report. Exact match is the share of captions that are right to the letter."),
            _do("Look at Sample outputs, mistakes first. Is a wrong colour as bad as a wrong traffic light?"),
            _do("The score counts both the same. What would you measure for an app that people rely on?"),
        ],
        "page": "evaluation",
    },
]

FINISH: dict[str, str] = {
    "title": "You taught a model to describe pictures",
    "text": "To use your own pictures, put them in a zip with a file manifest.jsonl that names each picture (image) and "
    "its sentence (caption), upload it under Datasets and train again. Photos are much harder than drawings: for those, "
    "start from a large model and fine-tune it with the Image captioning template.",
}

GUIDE = Guide(sample=SAMPLE, picture="street", story=STORY, steps=STEPS, finish=FINISH)
