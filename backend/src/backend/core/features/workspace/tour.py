"""The product tour (d21 Onboarding): the welcome and completion screens and the steps between them, in order. A section
step is followed by one step per feature, which opens the feature's page and explains it: what it is and how to use it.

``target`` is the element the UI highlights: for a feature of a sidebar section, the row's id in
``frontend/src/navigation/sections.js``. ``page`` is the id there of the page to open (none: stay on the page).
``controls`` of an instruction are names of buttons and fields as the page shows them; the first one on screen is marked
with the instruction's number."""

from __future__ import annotations

from typing import Any

WELCOME: dict[str, str] = {
    "title": "Welcome! Let's look around",
    "text": "This tour opens every page and explains what it is for and how to use it. Skip a section, or the whole "
    "tour, at any point. It changes nothing and brings you back to where you started. If you are editing something, "
    "save it first.",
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


def _do(text: str, *controls: str) -> dict[str, Any]:
    return {"text": text, "controls": list(controls)}


def _feature(target: str, title: str, text: str, *how: dict[str, Any], page: str | None = None) -> dict[str, Any]:
    return {"target": target, "page": page, "title": title, "text": text, "how": list(how)}


def _page(target: str, title: str, text: str, *how: dict[str, Any]) -> dict[str, Any]:
    """A feature whose sidebar row and page have the same id."""
    return _feature(target, title, text, *how, page=target)


STEPS: list[dict[str, Any]] = [
    {
        "target": "project",
        "page": "overview",
        "title": "Your project",
        "text": "A project keeps its data, models and runs together.",
        "how": [_do("Click here to switch projects."), _do("Choose New project… to create one.")],
    },
    {
        "target": "home",
        "page": "overview",
        "title": "Overview and Runs",
        "text": "Where the project stands and what is running.",
        "features": [
            _page(
                "overview",
                "Overview",
                "The project at a glance: run counts, best metric, model in production and recent activity.",
                _do("See who did what under Activity.", "Activity"),
                _do("Write things down and comment with your team under Notes.", "Notes"),
                _do("Go to the canvas with Run Pipeline.", "Run Pipeline"),
            ),
            _page(
                "runs",
                "Runs",
                "Every run of the project: its steps, progress, metrics and logs. A run appears here when you start a "
                "pipeline.",
                _do("Show only the runs that are active or that failed.", "Active"),
                _do("Pick a run in the list to follow it. While it is running you can pause, resume or stop it."),
                _do("Select several and compare them.", "Compare selected runs"),
            ),
            _page(
                "compare",
                "Compare",
                "Puts runs side by side to show what changed and which did better.",
                _do("Click Compare new, choose the kind of run and pick the runs.", "Compare new"),
                _do("Click Save comparison to keep it here, or Export CSV."),
            ),
            _page(
                "checkpoints",
                "Checkpoints",
                "The states a training run saved along the way. Training makes them for you.",
                _do("Open a run to see its checkpoints."),
                _do("Resume training from one, download it, or Promote it to a model."),
                _do("Set how many are kept under Retention…."),
            ),
        ],
    },
    {
        "target": "data",
        "page": "datasets",
        "title": "Data",
        "text": "Get your data in and ready for training.",
        "features": [
            _page(
                "datasets",
                "Datasets",
                "The data you uploaded or built: tables, text, or a ZIP of images.",
                _do("Add files with Import… or Upload…, or drop them on the page.", "Import", "Upload"),
                _do("Check a dataset's Statistics: columns, classes and quality checks.", "Statistics"),
                _do("Go back to an earlier state under Versions.", "Versions"),
                _do("Click Use in Pipeline to train on it.", "Use in Pipeline"),
            ),
            _page(
                "data-pipelines",
                "Data Pipeline",
                "Turns a source into a clean dataset, step by step, so you can repeat it when the data changes.",
                _do("Click New data pipeline.", "New data pipeline"),
                _do("In its editor, add a source step, then cleaning steps, and connect them."),
                _do("Preview the rows of a step, then click Build Dataset."),
            ),
            _page(
                "data-sources",
                "Sources",
                "Public hubs, such as the Hugging Face Hub, and your own storage.",
                _do("Pick a hub on the left and search it.", "Search Hugging Face Hub"),
                _do("Click Add Connection… to browse your own bucket or folder.", "Add Connection"),
                _do("Select a result and click Import… to save it as a dataset."),
            ),
            _page(
                "data-generators",
                "Generators",
                "Make synthetic training data when you do not have enough of your own.",
                _do("Click New generator and pick the kind of data.", "New generator"),
                _do("In its editor, adjust the settings and look at a Preview."),
                _do("Click Generate… to write a dataset."),
            ),
            _page(
                "labeling",
                "Labeling",
                "Label examples by hand, alone or as a team.",
                _do("Click New Labeling Task… and choose what to label.", "New Labeling Task"),
                _do("Open the task and label item by item with Submit."),
                _do("Click Save as Dataset Version when you are done."),
            ),
        ],
    },
    {
        "target": "build",
        "page": "builder",
        "title": "Build",
        "text": "Put together pipelines and models.",
        "features": [
            _page(
                "builder",
                "Pipeline Canvas",
                "Your saved pipelines. A pipeline connects stages, from data to deployment, and runs them in order.",
                _do("Click New pipeline.", "New pipeline"),
                _do("Click a pipeline to open it on the canvas."),
            ),
            _feature(
                "builder",
                "On the canvas",
                "This is where you put a pipeline together.",
                _do("Find a stage and drag it onto the canvas. Connect stages by their dots.", "Search stages"),
                _do("Click a stage to fill in its settings."),
                _do("Let Validate look for mistakes.", "Validate"),
                _do("Click Run, then follow it under Runs.", "Run"),
                page="scratch-canvas",
            ),
            _page(
                "studio",
                "Model Studio",
                "Design a neural network as a graph, with shapes checked as you build.",
                _do("Not sure what to build? The Task wizard starts from your task.", "Task wizard"),
                _do("Or click New model, then add components and connect them.", "New model"),
                _do("In the editor, try the model with Dry run, then click Use in Pipeline to train it."),
            ),
            _page(
                "components",
                "Components",
                "The building blocks for models, including your own.",
                _do("Search the library and click a component to read about it.", "Search components"),
                _do("Click New Component to write your own.", "New Component"),
                _do("Check it with Run Test, then register it to use it in Model Studio.", "Run Test"),
            ),
            _page(
                "templates",
                "Templates",
                "Ready-made pipelines, the quickest way to a first result.",
                _do("Filter by the kind of data you have, or search.", "Search templates"),
                _do("Pick one to see its stages and what it needs, and look at it with Open Preview.", "Open Preview"),
                _do("Click Use Template to start a project from it.", "Use Template"),
            ),
            _page(
                "automations",
                "Automations",
                "Rules that run pipelines by themselves, for example every night or when data changes.",
                _do("Click New, or start from a template.", "New"),
                _do("Set when it starts, its conditions and what it does, then click Save.", "Save"),
                _do("Try it right away with Run Now.", "Run Now"),
            ),
        ],
    },
    {
        "target": "train",
        "page": "recipes",
        "title": "Train",
        "text": "Tune training and find the best result.",
        "features": [
            _page(
                "recipes",
                "Recipes",
                "Training settings saved under a name, with their history. A Training stage uses one.",
                _do("Click New Recipe….", "New Recipe"),
                _do("Open it, fill in the settings and check the estimate."),
                _do("Save it, then run it or pick it in a Training stage."),
            ),
            _page(
                "sweeps",
                "Sweeps",
                "Tries many settings automatically and finds the best.",
                _do("Click New Sweep… and choose what to vary and which metric to improve.", "New Sweep"),
                _do("Open the sweep to follow its trials."),
                _do("Click Train Best Config to train with the winner."),
            ),
        ],
    },
    {
        "target": "ship",
        "page": "models",
        "title": "Ship",
        "text": "Check a model, put it to work and keep an eye on it.",
        "features": [
            _page(
                "models",
                "Models",
                "The registry of your models, with versions, metrics and lineage.",
                _do("Click Register… to add a model that a run trained.", "Register"),
                _do("Pick a version to see its results, or promote it to production."),
                _do("Click Deploy… to serve it as an API.", "Deploy"),
            ),
            _page(
                "evaluation",
                "Evaluation",
                "Reports on how good a model is and where it makes mistakes.",
                _do("Add an Evaluate stage after training and run the pipeline; its report appears here."),
                _do("Open a report to see its metrics, confusion matrix and hardest mistakes."),
                _do("Click Export PDF to share it."),
            ),
            _page(
                "deployments",
                "Deployments",
                "Models running as an API.",
                _do("Start from a model with Deploy…, or add a Deploy stage to a pipeline.", "Deploy a Model"),
                _do("Pick a deployment and try it with Send Request.", "Send Request"),
                _do("Create API keys for the apps that call it.", "API keys"),
            ),
            _page(
                "monitoring",
                "Monitoring",
                "The traffic, latency, input drift and alerts of a deployment. It fills up as requests come in.",
                _do("Deploy a model first.", "Deploy a Model"),
                _do("Click Alert Rules… to be told when something goes wrong.", "Alert Rules"),
            ),
            _page(
                "batch",
                "Batch Inference",
                "Runs a model over a whole dataset at once.",
                _do("Click New batch job… and choose the model and the data.", "New batch job"),
                _do("Start it and follow its progress here."),
                _do("Click Download Predictions when it is done.", "Download Predictions"),
            ),
            _page(
                "artifacts",
                "Artifacts",
                "Everything your runs produced: datasets, models, predictions and reports.",
                _do("Search by path, step or run.", "Search artifacts"),
                _do("Download a result, or see where it came from with Lineage.", "Lineage"),
            ),
        ],
    },
    {
        "target": "notifications",
        "page": "overview",
        "title": "Notifications",
        "text": "The bell tells you when a run finishes or fails.",
    },
    {
        "target": "tools",
        "page": "overview",
        "title": "Workspace",
        "text": "Your machine, search, settings, access and help.",
        "features": [
            _page(
                "compute",
                "Machine",
                "The machines that run your steps, how busy they are and what is waiting.",
                _do("Click Register Machine… to add another one.", "Register Machine"),
                _do("Use the list on the left for Team, Secrets, Plugins, the audit log, and API and SDK."),
            ),
            _feature(
                "search",
                "Search",
                "Jumps to any page, run, pipeline, dataset or model in an open project.",
                _do("Click here, or press Ctrl K (⌘K on a Mac)."),
                _do("Type a name and press Enter."),
            ),
            _page(
                "settings",
                "Settings",
                "How this server is set up: storage, workers, limits and more.",
                _do("Search for a setting, or pick a section below.", "Search settings"),
                _do("Change the ones that can be edited here and click Save. This needs the admin role.", "Save"),
            ),
            _page(
                "team",
                "Team and access",
                "Who can sign in, what they may do, and API tokens. To come back here, click All projects and choose "
                "Team and access under Platform.",
                _do("Click New Token… for a script or app of your own.", "New Token"),
                _do("Admins add people with Invite… and give them a role.", "Invite"),
            ),
            _feature(
                "help",
                "Help",
                "Start this tour again or open the getting-started checklist from here.",
            ),
        ],
    },
]


# Screens only platform admins see (the UI hides them from everyone else), so their tour features are left out too.
ADMIN_FEATURES = frozenset({"compute", "settings"})


def _for_member(step: dict[str, Any]) -> dict[str, Any]:
    features = step.get("features")
    if not features:
        return step
    return {**step, "features": [f for f in features if f["target"] not in ADMIN_FEATURES]}


def product_tour(admin: bool = True) -> dict[str, Any]:
    """The tour as the UI draws it; without ``admin``, without the admin-only screens."""
    return {
        "welcome": WELCOME,
        "steps": STEPS if admin else [_for_member(step) for step in STEPS],
        "finish": FINISH,
        "finish_without_project": FINISH_WITHOUT_PROJECT,
    }
