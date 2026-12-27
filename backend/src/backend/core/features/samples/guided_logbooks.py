"""The guided project "Ship's log": an encoder-decoder Transformer reads old logbook entries and writes the weather in
them as clean records. The platform prepares the entries and the model graph; training and judging it are the user's."""

from __future__ import annotations

from typing import Any

from backend.core.features.samples import data_logbooks
from backend.core.features.samples.catalog import Guide, Sample
from backend.core.features.samples.catalog import instruction as _do

SAMPLE = Sample(
    id="ships_log",
    title="Ship's log",
    modality="text",
    modality_label="Text pairs",
    description="Teach a Transformer to read the weather out of old ships' logbooks.",
    data_summary=f"{data_logbooks.LOG_ENTRIES:,} simulated logbook entries",
    estimate="about 15 minutes",
    pipeline_template_id="text_to_text",
    generate=data_logbooks.logbook_jsonl,
    settings={
        "training": {
            "modality": "text",
            "model_type": "graph",
            "model_graph": "{graph}",
            "graph_task": "seq2seq",
            "dataset_path": "{dataset}",
            "num_epochs": 10,
            "max_steps": 0,
            "batch_size": "32",
            "learning_rate": 1e-3,
            "early_stopping_patience": 0,
        },
        "evaluation": {
            "model_path": "@stage:training:model",
            "dataset_path": "{dataset}",
        },
    },
    graph_template="transformer_seq2seq",
    task_id="seq2seq",
)

STORY: list[dict[str, Any]] = [
    {
        "title": "The weather before weather stations",
        "text": "How warm, how windy, how stormy was the world two hundred years ago? Over the oceans there "
        "were no weather stations. But somebody wrote it down.",
        "picture": "ship_at_sea",
    },
    {
        "title": "The clue: ships' logbooks",
        "text": "Day after day, officers noted the wind, the sky and the air pressure in the ship's log. Many of these "
        "books survive, and climate scientists use them to look into the past.",
        "picture": "logbook",
    },
    {
        "title": "The problem",
        "text": "Everyone wrote in their own way. One notes “Fresh gale from SW”, another “SW fresh gale”. A computer "
        "needs the same facts in the same order every time, and there are far too many pages to type by hand.",
        "picture": "logbook",
    },
    {
        "title": "You will build the reader",
        "text": f"You get a new project with {data_logbooks.LOG_ENTRIES:,} simulated entries and a small Transformer. "
        "One half reads the entry, the other half writes the record. It is the design that machine translation made "
        "famous.",
        "picture": None,
    },
]

STEPS: list[dict[str, Any]] = [
    {
        "title": "Meet the logbook",
        "text": "Each row holds an entry as an officer might have written it (source) and the record we want (target).",
        "how": [
            _do("Open Preview and compare a few entries with their records.", "Preview"),
            _do("Find an entry with a gale. Which number, the force, stands for it in the record?"),
        ],
        "page": "datasets",
    },
    {
        "title": "Meet the reader and the writer",
        "text": "The encoder reads the entry. The decoder writes the record letter by letter, and looks back at the "
        "entry before every letter. This looking is called attention.",
        "how": [
            _do("Find the two inputs: source is the entry, target_in is what has been written so far."),
            _do(
                "Click a Transformer block in the right column, the writer. Its cross-attention looks back at the entry."
            ),
            _do("Causal is on, so the writer cannot peek at the letters that come next."),
        ],
        "page": "studio",
        "object": "graph",
    },
    {
        "title": "Teach it: add training",
        "text": "The model sees an entry and guesses the record, one letter at a time. Every wrong letter corrects it a "
        "little. We filled in the form for you.",
        "how": [
            _do("Open the filled-in form with the button below."),
            _do(
                "Scroll to the end of the form and click Add to Pipeline.",
                "Add to Pipeline",
            ),
        ],
        "page": "scratch-canvas",
        "stage": "training",
        "stage_label": "Open the training form",
        "done_when": "training_added",
    },
    {
        "title": "Test it: add evaluation",
        "text": "Can it read entries it has never seen? This stage lets it write whole records on its own and compares "
        "them with the right ones.",
        "how": [
            _do("Open the filled-in form with the button below."),
            _do(
                "Scroll to the end of the form and click Add to Pipeline.",
                "Add to Pipeline",
            ),
        ],
        "page": "scratch-canvas",
        "stage": "evaluation",
        "stage_label": "Open the evaluation form",
        "done_when": "evaluation_added",
    },
    {
        "title": "Set sail",
        "text": "Your pipeline is complete: train, then test.",
        "how": [_do("Click Run.", "Run")],
        "page": "scratch-canvas",
        "done_when": "run_started",
    },
    {
        "title": "Watch it learn to read",
        "text": "This takes about ten minutes on a laptop, so it is a good moment for a coffee.",
        "how": [
            _do("Pick your run in the list and watch the loss fall."),
            _do("Make a guess: what will it learn last, the date, the wind or the air pressure?"),
        ],
        "page": "runs",
        "done_when": "run_finished",
    },
    {
        "title": "Can you trust the reader?",
        "text": "This is the report on entries the model was not trained on.",
        "how": [
            _do("Click the row to open the report. Exact match is the share of records without a single wrong letter."),
            _do("Look at Sample outputs. Mistakes come first: which part did it get wrong?"),
            _do("One wrong digit in a record is easy to miss. How would you find such mistakes among a million?"),
        ],
        "page": "evaluation",
    },
]

FINISH: dict[str, str] = {
    "title": "You trained a translator",
    "text": "The same steps work for any pairs of texts: addresses, recipes, bills. Put them in a file with the columns "
    "source and target, upload it under Datasets and train again. Your entries were simulated; pages from real "
    "logbooks are messier and need more examples.",
}

GUIDE = Guide(sample=SAMPLE, picture="ship_at_sea", story=STORY, steps=STEPS, finish=FINISH)
