"""The product tour (d21 Onboarding): the welcome and completion screens and the steps between them, in order. A section
step is followed by one step per feature: what it is and how to use it. The UI maps each ``target`` to the element it
highlights; for a feature of a sidebar section that is the row's id in ``frontend/src/navigation/sections.js``."""

from __future__ import annotations

from typing import Any

WELCOME: dict[str, str] = {
    "title": "Welcome! Let's look around",
    "text": "This tour goes through every section and shows how to use each feature in it. Skip a section, or the "
    "whole tour, at any point. Nothing you have open changes.",
}

FINISH: dict[str, str] = {
    "title": "You're all set",
    "text": "That is the whole workspace. Open Help at the bottom of the sidebar whenever you want this tour again.",
}

FINISH_WITHOUT_PROJECT: dict[str, str] = {
    "title": "You're all set",
    "text": "Create or open a project, and the sections you just saw appear in its sidebar. Open Help at the bottom "
    "of the sidebar whenever you want this tour again.",
}


def _feature(target: str, title: str, text: str, *how: str) -> dict[str, Any]:
    return {"target": target, "title": title, "text": text, "how": list(how)}


STEPS: list[dict[str, Any]] = [
    {
        "target": "project",
        "title": "Your project",
        "text": "A project keeps its data, models and runs together.",
        "how": ["Click here to switch projects.", "Choose New project… to create one."],
    },
    {
        "target": "home",
        "title": "Overview and Runs",
        "text": "Where the project stands and what is running.",
        "features": [
            _feature(
                "overview",
                "Overview",
                "The project at a glance: run counts, best metric, model in production and recent activity.",
                "Open Notes to write things down and comment with your team.",
                "Click Run Pipeline to go to the canvas.",
            ),
            _feature(
                "runs",
                "Runs",
                "Every run with its progress, logs and results.",
                "Start a run from the Pipeline Canvas; it appears here.",
                "Open it to follow its steps and logs.",
                "Pause, resume or stop it while it is running.",
            ),
        ],
    },
    {
        "target": "data",
        "title": "Data",
        "text": "Get your data in and ready for training.",
        "features": [
            _feature(
                "datasets",
                "Datasets",
                "Your uploaded and built data, with statistics, quality checks and versions.",
                "Click Upload… or drop files on the page: tables, text, or a ZIP of images.",
                "Check the Preview and Statistics views.",
                "Click Use in Pipeline to train on it.",
            ),
            _feature(
                "data-pipelines",
                "Data Pipeline",
                "Turns a source into a clean dataset, step by step.",
                "Click New data pipeline.",
                "Add a source step, then the cleaning steps, and connect them.",
                "Preview a step's rows, then click Build Dataset.",
            ),
            _feature(
                "data-sources",
                "Sources",
                "Public hubs and your own connected storage.",
                "Pick a hub and search it, or click Add Connection… for your storage.",
                "Select a result and click Import… to save it as a dataset.",
            ),
            _feature(
                "data-generators",
                "Generators",
                "Make synthetic training data when you do not have enough of your own.",
                "Click New generator and pick the kind of data.",
                "Adjust its settings and look at a Preview.",
                "Click Generate… to write a dataset.",
            ),
            _feature(
                "labeling",
                "Labeling",
                "Label examples by hand, alone or as a team.",
                "Click New Labeling Task… and choose what to label.",
                "Open the task and label item by item with Submit.",
                "Click Save as Dataset Version when you are done.",
            ),
        ],
    },
    {
        "target": "build",
        "title": "Build",
        "text": "Put together pipelines and models.",
        "features": [
            _feature(
                "builder",
                "Pipeline Canvas",
                "Connects stages, from data to deployment, into one pipeline.",
                "Click New pipeline.",
                "Add stages, connect them and fill in their settings.",
                "Click Validate to check it, then run it.",
            ),
            _feature(
                "studio",
                "Model Studio",
                "Design a neural network as a graph, with shapes checked as you build.",
                "Click New model and pick a task, or start from a template.",
                "Add components and connect them.",
                "Try it with Dry run, then click Train.",
            ),
            _feature(
                "components",
                "Components",
                "The building blocks for models, including your own.",
                "Browse or search the library.",
                "Click New Component to write your own.",
                "Check it with Run Test and save it to use it in Model Studio.",
            ),
            _feature(
                "templates",
                "Templates",
                "Ready-made pipelines for images, text, tables and more.",
                "Pick a template to see its stages and what it needs.",
                "Click Open Preview to see it on the canvas, or Use Template to start a project from it.",
            ),
            _feature(
                "automations",
                "Automations",
                "Rules that run pipelines by themselves, for example every night.",
                "Click New and give the automation a name.",
                "Set when it starts, its conditions and what it does.",
                "Save it, and try it with Run Now.",
            ),
        ],
    },
    {
        "target": "train",
        "title": "Train",
        "text": "Tune training and find the best result.",
        "features": [
            _feature(
                "recipes",
                "Recipes",
                "Training settings saved under a name, with their history.",
                "Click New Recipe…",
                "Fill in the settings and check the estimate.",
                "Save it, then run it or pick it in a Training stage.",
            ),
            _feature(
                "compare",
                "Compare",
                "Puts runs side by side to show what changed and which did better.",
                "Click Compare new and choose the kind of run.",
                "Pick the runs to compare.",
                "Click Save comparison to keep it, or Export CSV.",
            ),
            _feature(
                "sweeps",
                "Sweeps",
                "Tries many settings automatically and finds the best.",
                "Click New Sweep… and choose the settings to vary and the metric to improve.",
                "Click Start Sweep and follow the trials.",
                "Click Train Best Config to train with the winner.",
            ),
            _feature(
                "checkpoints",
                "Checkpoints",
                "The states a training run saved along the way.",
                "Training saves them for you; open a run to see its checkpoints.",
                "Resume training from one, download it, or Promote it to a model.",
                "Set how many are kept under Retention…",
            ),
        ],
    },
    {
        "target": "ship",
        "title": "Ship",
        "text": "Check a model, put it to work and keep an eye on it.",
        "features": [
            _feature(
                "models",
                "Models",
                "The registry of your models, with versions, metrics and lineage.",
                "Click Register… to add a model that a run trained.",
                "Open a version to see its results, or promote it to production.",
                "Click Deploy… to serve it, or export it.",
            ),
            _feature(
                "evaluation",
                "Evaluation",
                "Reports on how good a model is and where it makes mistakes.",
                "Add an Evaluation stage after training and run the pipeline.",
                "Open its report here to see metrics and the hardest mistakes.",
                "Click Export PDF to share it.",
            ),
            _feature(
                "deployments",
                "Deployments",
                "Models running as an API.",
                "Click Deploy… on a model version, or add a Deployment stage.",
                "Open the deployment and try it with Send Request.",
                "Create API keys for the apps that call it.",
            ),
            _feature(
                "monitoring",
                "Monitoring",
                "The traffic, latency, input drift and alerts of a deployment.",
                "Deploy a model first; its numbers appear as requests come in.",
                "Click Alert Rules… to be told when something goes wrong.",
            ),
            _feature(
                "batch",
                "Batch Inference",
                "Runs a model over a whole dataset at once.",
                "Click New batch job… and choose the model and the data.",
                "Start it and follow its progress.",
                "Click Download Predictions when it is done.",
            ),
            _feature(
                "artifacts",
                "Artifacts",
                "Everything your runs produced: datasets, models, predictions and reports.",
                "Runs add their results here by themselves; search or filter by category.",
                "Open one to preview or download it.",
                "Click Lineage to see where it came from.",
            ),
        ],
    },
    {
        "target": "notifications",
        "title": "Notifications",
        "text": "The bell tells you when a run finishes or fails.",
        "requires_project": True,
    },
    {
        "target": "tools",
        "title": "Workspace",
        "text": "Your machine, search, settings, access and help.",
        "features": [
            _feature(
                "compute",
                "Machine",
                "What the machine is doing and which workers run your steps.",
                "Click here to open Compute.",
                "The list beside it also opens Team, Secrets, Plugins, Audit log, and API and SDK.",
            ),
            _feature(
                "search",
                "Search",
                "Jumps to any page, run, pipeline, dataset or model in an open project.",
                "Click here, or press Ctrl K (⌘K on a Mac).",
                "Type a name and press Enter.",
            ),
            _feature(
                "settings",
                "Settings",
                "How this server is set up: storage, workers, limits and more.",
                "Search for a setting or pick a section.",
                "Change the ones that can be edited here and click Save. This needs the admin role.",
            ),
            _feature(
                "access",
                "Access",
                "Who can sign in, what they may do, and API tokens.",
                "Click All projects here and choose Access under Platform.",
                "Click New token for a script or app of your own.",
                "Admins add people with Add user and give them a role.",
            ),
            _feature(
                "help",
                "Help",
                "Start this tour again or open the getting-started checklist from here.",
            ),
        ],
    },
]


def product_tour() -> dict[str, Any]:
    """The tour as the UI draws it."""
    return {
        "welcome": WELCOME,
        "steps": STEPS,
        "finish": FINISH,
        "finish_without_project": FINISH_WITHOUT_PROJECT,
    }
