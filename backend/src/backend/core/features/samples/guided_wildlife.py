"""The guided project "Forest camera": an encoder-decoder Transformer watches a clip of a wildlife camera, reads a question
and writes the answer. The platform prepares the clips and the model graph; training and judging it are the user's."""

from __future__ import annotations

from typing import Any

from backend.core.features.samples import data_wildlife
from backend.core.features.samples.catalog import Guide, Sample
from backend.core.features.samples.catalog import instruction as _do

SAMPLE = Sample(
    id="forest_camera",
    title="Forest camera",
    modality="video_text",
    modality_label="Video and text",
    description="Ask questions about what walked past a camera at night.",
    data_summary=f"{data_wildlife.CLIPS:,} simulated clips, each with a question and its answer",
    estimate="about 15 minutes",
    pipeline_template_id="text_to_text",
    generate=data_wildlife.wildlife_zip,
    settings={
        "training": {
            "modality": "video_text",
            "model_type": "graph",
            "model_graph": "{graph}",
            "graph_task": "seq2seq",
            "program_options": "target_field=caption",
            "dataset_path": "{dataset}",
            "num_epochs": 15,
            "max_steps": 0,
            "batch_size": "32",
            "learning_rate": 1e-3,
            "early_stopping_patience": 0,
        },
        "evaluation": {"model_path": "@stage:training:model", "dataset_path": "{dataset}"},
    },
    graph_template="video_question_answerer",
    task_id="seq2seq",
)

STORY: list[dict[str, Any]] = [
    {
        "title": "Who was here last night?",
        "text": "Rangers hang cameras in the forest to learn which animals live there. The cameras film whatever moves, "
        "night after night, and nobody has the time to watch it all.",
        "picture": "forest_camera",
    },
    {
        "title": "The problem",
        "text": "Every ranger wants to know something else. How many deer were there? Which way did the fox go? A model "
        "that only sorts clips into classes answers one question, always the same.",
        "picture": "forest_camera",
    },
    {
        "title": "The idea: watch and read together",
        "text": "Cut the clip into cubes and the question into letters, and put them in one row. The model can now look "
        "from every word to every moment of the clip, and then writes the answer that fits both.",
        "picture": "clip_and_question",
    },
    {
        "title": "You will build that model",
        "text": f"You get a new project with {data_wildlife.CLIPS:,} simulated clips and a small Transformer. It knows "
        "three animals and four questions. Large models work the same way with millions of clips.",
        "picture": None,
    },
]

_FORM = [
    _do("Open the filled-in form with the button below."),
    _do("Scroll to the end of the form and click Add to Pipeline.", "Add to Pipeline"),
]

STEPS: list[dict[str, Any]] = [
    {
        "title": "Meet the animals",
        "text": "Every clip comes with one question and its answer, shown below it.",
        "how": [
            _do("Open Preview and watch some clips.", "Preview"),
            _do("Which questions can you answer from a single picture, and for which do you need the whole clip?"),
        ],
        "page": "datasets",
    },
    {
        "title": "Meet the model",
        "text": "It has three inputs: video, question, and target_in, which is what it has written of the answer so far.",
        "how": [
            _do("Find the block Concat. Here the cubes of the clip and the letters of the question become one row."),
            _do("Click the first Transformer block below it. Here the question looks at the clip."),
            _do("Click a Transformer block in the right column, the writer. It looks back at both."),
        ],
        "page": "studio",
        "object": "graph",
    },
    {
        "title": "Teach it: add training",
        "text": "The model watches a clip, reads the question and guesses the answer letter by letter.",
        "how": _FORM,
        "page": "scratch-canvas",
        "stage": "training",
        "stage_label": "Open the training form",
        "done_when": "training_added",
    },
    {
        "title": "Test it: add evaluation",
        "text": "Now it is asked about clips that it has never seen.",
        "how": _FORM,
        "page": "scratch-canvas",
        "stage": "evaluation",
        "stage_label": "Open the evaluation form",
        "done_when": "evaluation_added",
    },
    {
        "title": "Send it into the forest",
        "text": "Your pipeline is complete: train, then test.",
        "how": [_do("Click Run.", "Run")],
        "page": "scratch-canvas",
        "done_when": "run_started",
    },
    {
        "title": "Watch it learn",
        "text": "This takes about ten minutes on a laptop. It soon knows what an answer to each question looks like, and "
        "only later which answer is true.",
        "how": [
            _do("Pick your run in the list and watch the loss fall."),
            _do("Make a guess: which of the four questions is the hardest?"),
        ],
        "page": "runs",
        "done_when": "run_finished",
    },
    {
        "title": "Would a ranger believe it?",
        "text": "This is the report on clips the model was not trained on.",
        "how": [
            _do("Click the row to open the report. Exact match is the share of answers that are right."),
            _do("Look at Sample outputs, mistakes first. Which questions does it get wrong?"),
            _do(
                "What would it answer about a badger, which it has never seen? How could it say that it does not know?"
            ),
        ],
        "page": "evaluation",
    },
]

FINISH: dict[str, str] = {
    "title": "You taught a model to answer questions about videos",
    "text": "For live answers, deploy it under Deployments and send it the last pictures of a camera with your question every "
    "few seconds. For your own clips, zip a folder videos with a file manifest.jsonl that has video, question and caption "
    "(the answer) in each line, and train again.",
}

GUIDE = Guide(sample=SAMPLE, picture="forest_camera", story=STORY, steps=STEPS, finish=FINISH)
