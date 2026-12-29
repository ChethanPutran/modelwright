"""The guided project "Safe wells": one problem taken through the whole platform. The user imports a messy survey, cleans
it in a data pipeline, trains, tunes and compares models, and evaluates, registers, deploys and monitors the best one."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

from backend.core.features.samples import data
from backend.core.features.samples.catalog import Guide, Sample
from backend.core.features.samples.catalog import instruction as _do

FLOOD_READINGS = 120  # monitoring needs 50 inputs before it measures drift (core/features/monitoring/drift.py)
CLEAN_DATASET = "wells-clean"
STEP_GAP = 190

SAMPLE = Sample(
    id="safe_wells",
    title="Safe wells",
    modality="tabular",
    modality_label="Tabular",
    description="Find wells with unsafe water, from a messy survey to a monitored model.",
    data_summary=f"{data.WELL_ROWS:,} simulated wells",
    estimate="about 30 minutes",
    pipeline_template_id="tabular_classifier",
    generate=data.wells_csv,
    settings={
        "training": {
            "modality": "tabular",
            "model_type": "graph",
            "recipe": "{recipe}",
            "model_graph": "{graph}",
            "dataset_path": "{clean_dataset}",
        },
        "evaluation": {"model_path": "@stage:training:model", "dataset_path": "{clean_dataset}"},
    },
    graph_template="mlp_classifier",
    num_classes=len(data.WELL_CLASSES),
)


def _data_pipeline() -> dict[str, Any]:
    """The finished cleaning pipeline, for a user who would rather not build it by hand."""
    steps: list[tuple[str, str, dict[str, Any]]] = [
        ("table_file", "Table file", {"dataset_id": "{dataset}"}),
        ("dedupe_rows", "Remove duplicate rows", {}),
        ("drop_missing", "Drop missing values", {}),
        ("select_columns", "Select columns", {"columns": "village", "mode": "drop"}),
        ("write_dataset", "Write dataset", {"dataset": CLEAN_DATASET, "format": "csv"}),
    ]
    nodes = [
        {
            "id": f"{step}-1",
            "step": step,
            "title": title,
            "summary": None,
            "settings": settings,
            "position": {"x": 40 + i * STEP_GAP, "y": 60},
        }
        for i, (step, title, settings) in enumerate(steps)
    ]
    ids = [n["id"] for n in nodes]
    return {
        "nodes": nodes,
        "edges": [{"source": a, "target": b} for a, b in pairwise(ids)],
    }


def _materials() -> dict[str, Any]:
    return {
        "data_pipeline": _data_pipeline(),
        "sweep": {
            "name": "Find better settings",
            "recipe_id": "{recipe}",
            "strategy": "random",
            "objective.metric": "val_accuracy",
            "objective.direction": "maximize",
            "max_trials": 8,
            "parallel_trials": 2,
            "pruner.kind": "none",
            "search_space": [
                {"key": "learning_rate", "kind": "log_uniform", "low": 0.0001, "high": 0.03},
                {"key": "num_epochs", "kind": "choice", "values": ["5", "15", "30"]},
            ],
        },
        "request": {"inputs": data.well_readings(FLOOD_READINGS, flooded=True)},
    }


STORY: list[dict[str, Any]] = [
    {
        "title": "Clear water can still be poison",
        "text": "In Bangladesh and many other places, families drink from wells that reach into ground with natural "
        "arsenic. It has no colour, no smell and no taste, and it makes people ill only after years.",
        "picture": "wells",
    },
    {
        "title": "The clue: depth and chemistry",
        "text": "Of two wells a few steps apart, one can be safe and the other not. Yet there is a pattern: arsenic "
        "often comes with certain depths and with iron in the water, and those are quick to measure.",
        "picture": "wells",
    },
    {
        "title": "The problem",
        "text": "A reliable laboratory test takes time and money, and there are millions of wells. A model could tell a "
        "survey team which wells to test first. But the field data is messy, and wells change after a flood.",
        "picture": "survey",
    },
    {
        "title": "You will take it all the way",
        "text": "Import the survey, clean it, train a model, tune it, compare, evaluate, put it online and watch it at "
        f"work. The {data.WELL_ROWS:,} wells are simulated, so never use this model to judge a real one. You can leave "
        "at any time and continue later.",
        "picture": None,
    },
]

DATA, BUILD, TUNE, SHIP, LIVE, BACK = "Data", "Build", "Tune", "Ship", "Go live", "Look back"
RUN_FAILED = "The run did not finish. Open it to see why, fix the pipeline and run it again."

STEPS: list[dict[str, Any]] = [
    {
        "chapter": DATA,
        "title": "Import the survey",
        "text": "The survey team sent a table: one row per well, with what they measured and the laboratory's answer.",
        "how": [
            _do("Download the survey with the button below."),
            _do("Click Import… or Upload… and choose the file wells.csv.", "Import", "Upload"),
        ],
        "page": "datasets",
        "action": "download_data",
        "action_label": "Download wells.csv",
        "done_when": "dataset_imported",
    },
    {
        "chapter": DATA,
        "title": "Get to know the data",
        "text": "Never train on data you have not looked at. The last column, water, is what the model will learn to "
        "predict.",
        "how": [
            _do("Statistics shows every column. Which ones have missing values?", "Statistics"),
            _do("Look at a few rows under Preview. One column is text: a model needs numbers.", "Preview"),
            _do("Every import and change is kept under Versions.", "Versions"),
        ],
        "page": "datasets",
    },
    {
        "chapter": DATA,
        "title": "Start a data pipeline",
        "text": "Some wells were entered twice, some readings are missing, and village is text. You could fix that by "
        "hand once. A data pipeline does it again for every new survey.",
        "how": [_do("Click New data pipeline and name it, for example Clean wells.", "New data pipeline")],
        "page": "data-pipelines",
        "done_when": "data_pipeline_created",
    },
    {
        "chapter": DATA,
        "title": "Build the cleaning steps",
        "text": "Add five steps from the list on the left and connect each to the next by the dots at their sides.",
        "how": [
            _do("Table file: choose your wells dataset. Then Remove duplicate rows and Drop missing values."),
            _do("Select columns: enter village as the column and set the mode to Drop."),
            _do(f"Write dataset: name it {CLEAN_DATASET}. Then click Save.", "Save"),
        ],
        "page": "data-pipelines",
        "object": "data_pipeline",
        "action": "fill_data_pipeline",
        "action_label": "Build it for me",
        "done_when": "data_pipeline_ready",
    },
    {
        "chapter": DATA,
        "title": "Build the clean dataset",
        "text": "Check the result on a few rows first, then run the pipeline on all of them.",
        "how": [
            _do(
                "Click the last step and preview its rows. Each step shows how many rows it lets through.",
                "Preview 200 rows",
            ),
            _do("Click Build Dataset. It takes a few seconds.", "Build Dataset"),
        ],
        "page": "data-pipelines",
        "object": "data_pipeline",
        "done_when": "dataset_built",
        "if_failed": "The new dataset still has missing values or a text column besides water. Check the steps, then "
        "build it again.",
    },
    {
        "chapter": BUILD,
        "title": "Meet the model",
        "text": "This small neural network takes six readings of a well and gives two scores: safe and unsafe. We made "
        "it for you; in Model Studio you can draw your own.",
        "how": [
            _do("Click a block to see its settings."),
            _do("Click Dry run to send a made-up example through and check that everything fits.", "Dry run"),
        ],
        "page": "studio",
        "object": "graph",
    },
    {
        "chapter": BUILD,
        "title": "Write a recipe",
        "text": "A recipe keeps training settings under a name, with their history, so that you can repeat and improve "
        "them.",
        "how": [
            _do("Click New Recipe… and name it, for example Well recipe.", "New Recipe"),
            _do(f"Choose the model graph and the dataset {CLEAN_DATASET}, then click Create."),
        ],
        "page": "recipes",
        "done_when": "recipe_created",
        "if_failed": f"This recipe needs a model graph and the dataset {CLEAN_DATASET}. Create another one with both.",
    },
    {
        "chapter": BUILD,
        "title": "Choose a careful start",
        "text": "The learning rate is how big a step the model takes when it learns from a mistake. Nobody knows the "
        "right one yet, so start very small.",
        "how": [
            _do("Enter 0.00005 as Learning Rate."),
            _do(
                "Enter 0 as Max steps, so that the number of epochs, rounds through all the data, decides when to stop."
            ),
            _do("Click Save.", "Save"),
        ],
        "page": "recipes",
        "object": "recipe",
        "done_when": "recipe_set_up",
    },
    {
        "chapter": BUILD,
        "title": "Create a pipeline",
        "text": "A pipeline puts the stages in order, here training and then testing, and runs them as one.",
        "how": [_do("Click New pipeline and name it, for example Well finder.", "New pipeline")],
        "page": "builder",
        "done_when": "pipeline_created",
    },
    {
        "chapter": BUILD,
        "title": "Add training",
        "text": "This stage teaches the model with your recipe and your clean data. We filled in the form for you.",
        "how": [
            _do("Open the filled-in form with the button below."),
            _do("Scroll to the end of the form and click Add to Pipeline.", "Add to Pipeline"),
            _do("Click Save.", "Save"),
        ],
        "page": "builder",
        "object": "pipeline",
        "stage": "training",
        "stage_label": "Open the training form",
        "done_when": "training_added",
    },
    {
        "chapter": BUILD,
        "title": "Add evaluation",
        "text": "This stage tests the model on wells that were held back from training.",
        "how": [
            _do("Open the filled-in form with the button below."),
            _do("Scroll to the end of the form and click Add to Pipeline.", "Add to Pipeline"),
            _do("Click Save.", "Save"),
        ],
        "page": "builder",
        "object": "pipeline",
        "stage": "evaluation",
        "stage_label": "Open the evaluation form",
        "done_when": "evaluation_added",
    },
    {
        "chapter": BUILD,
        "title": "Run your first model",
        "text": "Make a guess first: about half of the wells are unsafe, so flipping a coin gets half of them right. "
        "How much better will the model be?",
        "how": [
            _do("Click Validate to check the pipeline for mistakes.", "Validate"),
            _do("Click Run. It copies your saved pipeline to a fresh canvas; click Run there to start.", "Run"),
        ],
        "page": "builder",
        "object": "pipeline",
        "done_when": "run_finished",
        "if_failed": RUN_FAILED,
    },
    {
        "chapter": BUILD,
        "title": "Read the report",
        "text": "Probably not much better than the coin! That is normal for a first try: with such small steps, the model "
        "had hardly learned anything when it stopped.",
        "how": [
            _do("Open the report and find the accuracy."),
            _do("The confusion matrix shows the mistakes: unsafe wells called safe are the dangerous ones."),
        ],
        "page": "evaluation",
    },
    {
        "chapter": TUNE,
        "title": "Let a sweep find better settings",
        "text": "How fast should the model learn, and for how long? Instead of guessing, a sweep trains eight models "
        "with different settings and ranks them.",
        "how": [
            _do("Open the filled-in form with the button below. It varies the learning rate and the epochs."),
            _do("Click Start Sweep.", "Start Sweep"),
        ],
        "page": "sweeps",
        "action": "open_sweep_form",
        "action_label": "Open the sweep form",
        "done_when": "sweep_started",
    },
    {
        "chapter": TUNE,
        "title": "Watch the trials",
        "text": "Each dot is one trained model. This takes about half a minute.",
        "how": [
            _do("Open your sweep. In the first chart, which learning rates do well?"),
            _do("Remember the learning rate and the epochs under Best config; you need them next."),
        ],
        "page": "sweeps",
        "object": "sweep",
        "done_when": "sweep_finished",
        "if_failed": "The sweep ended without a finished trial. Open one of its runs to see why, then start another.",
    },
    {
        "chapter": TUNE,
        "title": "Improve the recipe",
        "text": "Put the winning settings into your recipe. It becomes revision 2, and revision 1 is kept.",
        "how": [
            _do("Enter the winner's Epochs and Learning Rate.", "Epochs"),
            _do("Click Save.", "Save"),
        ],
        "page": "recipes",
        "object": "recipe",
        "done_when": "recipe_improved",
    },
    {
        "chapter": TUNE,
        "title": "Run it again",
        "text": "You change nothing in the pipeline: its training stage uses the latest revision of the recipe.",
        "how": [_do("Click Run, and once more on the fresh canvas.", "Run")],
        "page": "builder",
        "object": "pipeline",
        "done_when": "rerun_finished",
        "if_failed": RUN_FAILED,
    },
    {
        "chapter": TUNE,
        "title": "Compare before and after",
        "text": "Did it really help, and what made the difference? Put the two runs side by side.",
        "how": [
            _do("Click Compare new and choose Training.", "Compare new"),
            _do(
                "It opens with your newest runs. Keep the first, remove the others, which are from the sweep, and add your "
                "very first training run with Add run…. Below the chart are the settings that differ."
            ),
            _do("Click Save comparison to keep it.", "Save comparison"),
        ],
        "page": "compare",
        "done_when": "comparison_saved",
    },
    {
        "chapter": SHIP,
        "title": "Would you trust it?",
        "text": "A better score is not enough. Look at which mistakes the new model makes.",
        "how": [
            _do("Open the newest report. How many unsafe wells does it still call safe?"),
            _do("Look at the hardest mistakes. Would you have known better?"),
            _do("Decide: good enough to choose which wells to test first?"),
        ],
        "page": "evaluation",
    },
    {
        "chapter": SHIP,
        "title": "Register the model",
        "text": "The registry holds the models you mean to use, with their versions, metrics and origin.",
        "how": [
            _do("Click Register… and name it well-finder.", "Register"),
            _do("Choose the task Tabular classification and, as first version, the Training of your latest run."),
        ],
        "page": "models",
        "done_when": "model_registered",
        "if_failed": "This model has no version yet. Open the menu next to Deploy… and choose Add version….",
    },
    {
        "chapter": SHIP,
        "title": "Promote it",
        "text": "Marking a version as production tells your team, and your automations, which one counts.",
        "how": [
            _do("Click Promote v1… and choose Promote to production.", "Promote v1"),
            _do(
                "The lineage shows the run, the data and the code it came from. In the same menu are a model card to "
                "fill in and the export formats."
            ),
        ],
        "page": "models",
        "done_when": "model_promoted",
    },
    {
        "chapter": SHIP,
        "title": "Predict a whole table",
        "text": "The survey team wants an answer for every well at once. That is a batch job; it needs no server.",
        "how": [
            _do("Click New batch job….", "New batch job"),
            _do(
                f"Model: the first suggestion, which is your newest. Inputs: the one with {CLEAN_DATASET} in its path. "
                "Leave the rest and click Start."
            ),
            _do("Look at the predictions and how sure the model is of each."),
        ],
        "page": "batch",
        "done_when": "batch_finished",
        "if_failed": "The batch job did not finish. Open it to see why, then start another one.",
    },
    {
        "chapter": LIVE,
        "title": "Put it online",
        "text": "As a server, the model can answer an app in the field. This needs Docker on the machine that runs "
        "Modelwright. The first time takes several minutes and downloads about 1 GB. No Docker? Skip this part.",
        "how": [
            _do("Click Deploy… and confirm.", "Deploy"),
            _do("Follow it under Deployments until it is healthy."),
        ],
        "page": "models",
        "done_when": "deployment_healthy",
        "if_failed": "The deployment failed. Is Docker running? Its reason is shown under Deployments. Deploy it again, "
        "or skip this part.",
        "optional": True,
    },
    {
        "chapter": LIVE,
        "title": "Ask it about one well",
        "text": "Here is a well 35 metres deep with a lot of iron. What does your model say?",
        "how": [
            _do("Copy the request below and paste it into the field under Try it."),
            _do("Click Send Request.", "Send Request"),
            _do("Change the depth to 200 and ask again."),
        ],
        "page": "deployments",
        "object": "deployment",
        "snippet": '{"inputs": [{"depth_m": 35, "age_years": 12, "iron_mg_l": 6.2, "ph": 7.3, "conductivity_us_cm": 700, '
        '"temperature_c": 26.1}]}',
        "done_when": "request_answered",
    },
    {
        "chapter": LIVE,
        "title": "Then the flood comes",
        "text": f"Rain water runs into the wells and changes their chemistry. Send the readings of {FLOOD_READINGS} "
        "flooded wells to your model and see whether Monitoring notices.",
        "how": [
            _do("Send the readings with the button below."),
            _do("Wait up to a minute, then look at Input drift. Which readings changed?"),
        ],
        "page": "monitoring",
        "action": "send_request",
        "action_label": "Send the flooded wells",
        "done_when": "drift_measured",
    },
    {
        "chapter": LIVE,
        "title": "Be warned next time",
        "text": "The model still answers, but it never saw wells like these, so its answers are less reliable. An "
        "alert tells you before anyone relies on them.",
        "how": [
            _do("Click Alert Rules… and look at the rules.", "Alert Rules"),
            _do("Change the threshold for input drift, or add a rule for iron_mg_l, and save."),
        ],
        "page": "monitoring",
    },
    {
        "chapter": LIVE,
        "title": "Let it repair itself",
        "text": "An automation can run your pipeline again when the data drifts.",
        "how": [
            _do("Click From template and choose Retrain when a deployment drifts.", "From template"),
            _do("Click the cards to choose your deployment and, twice, your pipeline."),
            _do("Click Save.", "Save"),
        ],
        "page": "automations",
        "done_when": "automation_saved",
    },
    {
        "chapter": BACK,
        "title": "Everything you made",
        "text": "Each file is here with the step that made it, so you can always say where a prediction came from.",
        "how": [
            _do("Follow a model back to the survey with Lineage.", "Lineage"),
            _do("If you put the model online, stop it under Deployments when you no longer need it."),
        ],
        "page": "artifacts",
    },
]

FINISH: dict[str, str] = {
    "title": "From a messy table to a watched model",
    "text": "You imported, cleaned, trained, tuned, compared, evaluated and shipped, the way real projects go. Try it "
    "with a table of your own: put what you want to predict in the last column and start with a data pipeline.",
}

GUIDE = Guide(
    sample=SAMPLE,
    picture="wells",
    story=STORY,
    steps=STEPS,
    finish=FINISH,
    imports_data=True,
    materials=_materials,
)
