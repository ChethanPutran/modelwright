# User guide

## Product tour

The first time you open Modelwright, a tour shows you around: it opens every page, says what it is for and how to use it,
and marks the buttons it talks about with the same numbers as in the text. It changes nothing and brings you back to
where you started. Use **Next** and **Previous** (or the arrow keys), **Skip section** to go on to the next
section, and **Skip tour** (or Esc) to leave. Once finished or
skipped it does not start by itself again, in any browser. To repeat it, open **Help** (the question mark at the bottom
of the sidebar) and choose **Take the tour**. With sign-in off, everyone on the server counts as the same user.

### Build a project step by step

Instead of looking around you can build something: choose a project on the tour's first or last screen, or under
**Help → Build a project step by step**. It first tells the problem, then creates a project for it. You do the work with
the app's own buttons; a card says what to do and why, and goes on once a step is done. If the card, or a box of
the tour, is in the way, drag it by its top line (or move its grip with the arrow keys).

- **Hidden planets** (about 5 minutes): planets around other stars are too faint to photograph, but a star dims when one
  passes in front of it. The data (600 simulated stars) and a small model are ready; you add training and evaluation, run
  them and read the result.
- **Galaxy painter** (about 10 minutes, with the Generative models plugin): astronomers test their software on galaxies that do not exist. You train a small
  diffusion Transformer on 800 simulated galaxies with flow matching and watch its pictures turn from noise into galaxies.
- **Ship's log** (about 15 minutes): old logbooks hold weather from long before there were weather stations at sea. You
  train an encoder-decoder Transformer to turn their entries into clean records, and read its answers beside the right ones.
- **Street eyes** (about 15 minutes, with the Vision plugin): an app that tells a blind person what a camera sees. You train an encoder-decoder that
  cuts drawn street pictures into tiles and writes a sentence about them. It is never meant for crossing a real road.
- **Storm watch** (about 10 minutes, with the Video plugin): a rain radar that warns of storms before they get worse. You sample frames from radar
  clips and train a video Transformer that tells growing storms from fading ones, which no single frame shows.
- **Lights out** (about 10 minutes): which places lost their power after a storm? You train a graph network in which places
  listen to their neighbours, and find out why it cannot see far enough.
- **Forest camera** (about 15 minutes, with the Video plugin): ask a wildlife camera which animal came by and where it went. You train a model that
  watches a clip, reads your question and writes the answer.
- **Deep-sea film** (about 30 minutes, with the Video plugin): make short films of jellyfish that do not exist. You train a small video diffusion
  Transformer and watch its clips come out of the noise.
- **Safe wells** (about 30 minutes): find wells whose water holds arsenic, from a messy survey (1,500 simulated wells,
  never for judging a real one) to a monitored model. You import the survey, clean it in a data pipeline, write a recipe,
  build and run a pipeline, tune it with a sweep, compare the runs, register and promote the model, predict a whole table,
  deploy it, watch the inputs drift after a flood and set up an automation that retrains. Deploying needs Docker; without
  it, **Skip this part**.

**Leave** keeps your place: **Help → Continue the guided project** in the same browser. Starting another project ends
the guide of the first one but keeps what you made. The projects are normal ones, so delete them like any other.

## Settings

**Settings** (admins) shows the configuration in effect, read from `backend/.env`. Most values are changed by editing
that file and restarting the API. A few can be changed on the screen: enter a value within the range shown next to it
and press **Save**. A value out of range is refused, with the reason under the field.

The settings are grouped into tabs (General, Execution, Machines, Costs & quotas, Storage, Data inputs, Security,
Deployment), each in titled groups. The search box above the tabs finds a setting by its name, its variable (e.g.
`REDIS_URL`) or its help text, across every tab. A setting that only matters for a choice (the Redis settings for shared
workers, the S3 settings for the S3 artifact store, an assistant provider's key) is shown only while that choice is
made; search still finds it and says when it is used. A dot on a tab marks unsaved changes there.
Settings most installations leave at their default (timeouts, provider API addresses, sub-folders of the runtime folder,
OIDC details beyond issuer and client) are folded under "Show N advanced settings" in their group; one with an edit or a
value waiting for a restart stays in view. Values saved here that only apply after an API restart are listed in a note
above the form, and their tabs carry ↻ until the restart.

| Setting | Variable | Takes effect |
|---|---|---|
| Parallel steps | `PIPELINE_WORKERS` | At once; limits the steps run by the API itself (local mode) |
| Upload limit (MB) | `MAX_UPLOAD_MB` | From the next upload |
| Scraper rate ceiling (requests/s) | `SCRAPER_MAX_REQUESTS_PER_SECOND` | From the next run; shared workers after they restart |

Saved values are kept in `var/config/runtime_settings.json` and override `backend/.env`; delete that file (and restart)
to go back to the `.env` values. Every change is recorded in the audit log.

## Assistant on a local model

The chat assistant (the Assistant plugin, installed from the Plugins screen) answers with Claude (`ANTHROPIC_API_KEY`) or with a model you run yourself behind an
OpenAI-compatible API, such as vLLM. For a local model set, in `backend/.env` (or the shell / root `.env` for Docker
Compose, which passes them to the backend):

```
ASSISTANT_PROVIDER=openai
ASSISTANT_BASE_URL=http://localhost:8001/v1     # Compose: http://host.docker.internal:8001/v1
ASSISTANT_MODEL=<the name the server serves>    # see GET <base url>/models
ASSISTANT_API_KEY=                              # only if the server was started with --api-key
```

and restart the API. The assistant needs **tool calls**, so start vLLM with them on, for example
`vllm serve <model> --port 8001 --enable-auto-tool-choice --tool-call-parser hermes` (the parser depends on the model;
see the vLLM docs). Without them the assistant answers "The local model server cannot use tools". From Compose the
server must listen on an address the Docker network can reach (`--host 0.0.0.0` or the `docker0` address, not only
`127.0.0.1`); keep it off the public network with a firewall. Small models follow the tools less reliably than Claude:
the assistant only proposes drafts, and you still accept each step on the canvas.

### Asking from any screen

The round button in the bottom-right corner opens the assistant on every screen. It is told which screen you are on, so
"why did this fail?" works on a run's page, and it can explain where something is and how to use it. The chat stays open
while you move between screens and goes on after a reload; **New chat** starts over. A drafted pipeline has **Open on the
canvas**, which shows the same chat beside the canvas, where you accept its steps. On the Pipeline Canvas and in Model
Studio the button opens the assistant pane those screens already have. While the plugin or its model is missing, the chat
says so and links to the screen where you add it.

## Team and access

**Workspace settings > Team and access** (also behind **Share…** on a project's Overview) shows your role and what each
role allows, who is in the open project, and your API tokens.

- **Members of a project:** the project's owner adds people, changes their role in it and removes them. Everyone can open
  the Default project, with their workspace role.
- **Workspace members, invites and everyone's tokens** are shown to workspace owners. **Invite…** is for people with an
  email address; **Add Account…** is for a script or service, which signs in with a token you make for it.

Create, open and delete projects on the **Projects** page.

## Python SDK and the `mw` command

`sdk/` holds `modelwright-sdk` (`pip install ./sdk`). Set `MW_URL` (default `http://localhost:8000/api/v1`), `MW_TOKEN`
(when the server has authentication on) and `MW_PROJECT`, then `mw run <saved pipeline>` starts a run and follows it,
`mw status [run]`, `mw logs <run> --tail 50`, `mw models`, `mw datasets` and `mw deployments`. The pipeline page's Code
view (format Python) writes the same pipeline as SDK code. The API & SDK screen shows snippets for your project.

## Connecting a chat assistant (MCP)

`mcp-server/` holds an MCP server, so an assistant such as PAI can check on runs and start saved pipelines for you. Set
`MW_MCP_TOKEN` (at least 32 characters) and, when Modelwright has authentication on, `MW_TOKEN` with the role `viewer`
(read only) or `developer` (may also start and control runs), then run `cd mcp-server && uv run modelwright-mcp`. The
address is `http://127.0.0.1:9101/mcp`. Settings, tools and the Docker set-up are in `mcp-server/README.md`.

## Adding a machine as a worker

With `ORCHESTRATION_BACKEND=shared_memory`, Compute > Register Machine gives a one-time join command. Run it on the new
machine within the token's lifetime, with the Redis host replaced by an address that machine can reach (in the Compose
stack Redis is called `redis` and is not published; ISS-0487). Add `-d` to run the worker in the background:

```bash
REDIS_URL=redis://:<password>@<server>:6379/0 MW_JOIN_TOKEN=<token> \
  python -m backend.core.pipeline.engine.orchestration.runner node-agent -d
```

This starts the machine's node agent, which runs its workers. The machine then shows under Compute > Nodes and
workers > Discovered; Add it to choose its workers (until then it runs one worker with every GPU). It prints the process id and its log file (under `LOG_PATH`), keeps running after the terminal is
closed, and refuses to start a second copy. Stop it with `kill <pid>`. Restart it with the same `MW_JOIN_TOKEN`: the
machine that used a token may use it again, and signs its results with a key made from it (with
`COMPUTE_REQUIRE_REGISTRATION` a worker does not start without it). The same flag works for `coordinator` and `worker`.

A worker installed as a package (the dialog's install command) keeps everything in `~/.modelwright`: its settings in
`.env` and what it writes in `var/`. Set `MW_HOME` for another folder. When the server uses an object store, put the
store's settings there before you join, with `chmod 600` as the file holds keys:

```bash
# ~/.modelwright/.env (in a checkout: backend/.env)
ARTIFACT_STORE=s3
S3_ENDPOINT_URL=http://<server>:<port>
S3_BUCKET=<bucket>
S3_ACCESS_KEY_ID=<key>
S3_SECRET_ACCESS_KEY=<secret>
```

The `mw-worker` command does all of this from one place. Install its wheel and the backend's, both attached to the
server's release, and run:

```bash
pip install --find-links <folder with both wheels> 'modelwright-worker[gpu]'   # CPU only: see its README
mw-worker init      # asks for the Redis address, join token, artifact store and an optional SSH tunnel
mw-worker tunnel    # only with a tunnel
mw-worker start     # checks that Redis accepts the login, then starts the node agent in the background
mw-worker status    # the agent, this machine's workers and their jobs; --all for every machine
mw-worker stop      # the agent only; --workers also stops its workers after their current step
```

It keeps the join token in its settings, as results are signed with a key made from it. Details are in
`modelwright-worker/README.md`.

### Several workers on one machine

Each worker is one process; a machine with several GPUs can run one worker per GPU so a crash or an out-of-memory error
in one does not stop the others. Pin a worker to GPUs with `--gpus` (`none` for a CPU-only worker) and name the job
pools it is meant for with `--pools` (`gpu`, `cpu`, `deploy`):

```bash
python -m backend.core.pipeline.engine.orchestration.runner pipeline-worker --gpus 0 --pools gpu -d
python -m backend.core.pipeline.engine.orchestration.runner pipeline-worker --gpus 1 --pools gpu -d
```

Or let the node agent run and supervise them: it starts one worker per GPU plus a CPU worker (`--layout auto`; the
default is one worker with every GPU), restarts a worker that dies (with a growing delay, and not after five crashes in
ten minutes), and lets the workers keep running if the agent itself stops. Worker logs go to `LOG_PATH/units/`.

```bash
REDIS_URL=... MW_JOIN_TOKEN=<token> python -m backend.core.pipeline.engine.orchestration.runner node-agent --layout auto -d
```

All the workers of a machine show as one machine on the Compute screen. A worker stopped with `kill <pid>` (SIGTERM)
finishes its current step first.

### Nodes and workers on the Compute page

`Add compute…` adds this machine (the platform starts its agent; one worker per GPU plus a CPU worker) or another
server (the registration command above, or the SSH panel). `Edit workers…` sets a node's workers: the GPUs each one
gets (several workers on one GPU need "share GPUs" and a memory fraction each), the pools it takes, limits and an
optional price per hour; the plan is checked before it is saved and the agent applies it live. Restart, Drain (finish
the step, then stop), Start and Stop now act on one worker. `Check reachability` tests Redis and the artifact store
from the platform; each agent reports the same checks from its machine. With nodes on other machines, set
`ARTIFACT_STORE=s3` so a step finds its inputs.

Cloud GPU machines: `Provision…` in "Provisioned GPU machines" starts a worker over SSH on a machine you already have,
or, with the `cloud` plugin, creates one: a Lambda Cloud instance (instance type and region; needs `COMPUTE_LAMBDA_API_KEY`, the SSH key
registered at Lambda as `COMPUTE_LAMBDA_SSH_KEY_NAME` with its private key in `COMPUTE_CLOUD_SSH_KEY_PATH`, and
`COMPUTE_WORKER_PACKAGE`, which the instance installs) or a RunPod pod (GPU type, optional data center; needs
`COMPUTE_RUNPOD_API_KEY` and a `COMPUTE_WORKER_IMAGE` RunPod can pull). The machine must reach Redis. `Stop…` deletes a
created machine; its price per GPU-hour stays on the steps it ran.

Kubernetes: a node of kind `kubernetes` runs its workers as pods (runtime "Automatic" or "Kubernetes pods"). Run its
agent where it can reach the cluster's API, with the `distributed` plugin on its machine (`uv sync --extra plugin-distributed`), `COMPUTE_KUBERNETES_CONTEXT` (empty = the
in-cluster service account or the current kubeconfig context), `COMPUTE_KUBERNETES_NAMESPACE`, `COMPUTE_WORKER_IMAGE`
and `ARTIFACT_STORE=s3` (pods share no disk with the platform). GPUs come from the cluster's NVIDIA device plugin: a
worker's GPU list gives only how many it gets. Stopping a worker lets it finish its step for up to
`COMPUTE_KUBERNETES_DRAIN_SECONDS`.

Each step goes to a worker whose pools fit it: training, evaluation, optimization and batch inference to `gpu`,
deployment to `deploy`, the rest to `cpu`; an idle GPU worker also takes CPU steps (Settings > Execution, "Idle GPU
units take CPU steps"). A step's Advanced fields can name a pool, a number of GPUs or a node. A step waits, with the
reason in the Compute queue, while the fitting workers are busy, and fails at once when no worker could ever run it.
Workers started without an agent keep taking any step. The run view shows the worker that ran each step.

Several projects share the workers. When steps of different projects wait for the same workers, the project that used
the least compute recently goes first (Settings > Costs & quotas, "Fair-share window"), then the more urgent run,
then the older one. To guarantee a project capacity, pick it in a worker's "Projects" column in `Edit workers…`: that
worker then runs only that project's steps. Default limits per project (concurrent steps, GPU-hours per month,
memory) are in the same Settings group; a project can override them from Compute.

With "Preempt lower-priority steps" on (Settings > Execution), a more urgent step that cannot start makes room by
preempting a less urgent one: of its own project when it waits for a worker or for the project's quota, of any project
when the machine's memory is short. A training step is asked to save a
checkpoint and end; it has the "Preemption grace" (120 seconds by default) before it is cancelled, then waits in the
queue again and continues from that checkpoint. Other steps are cancelled at once and start over. The step's history
lists each preemption.

A node's workers run as processes (the default) or as Docker containers, picked with "Runtime" in `Edit workers…`.
Containers give hard CPU and memory limits and their own filesystem; they need Docker on the node, the NVIDIA container
toolkit for GPUs, and `COMPUTE_WORKER_IMAGE` (an image built from `backend/Dockerfile`, with `TORCH_EXTRA=cu` for GPUs)
in the node's `.env`. "Automatic" uses containers when a worker sets CPU, memory or GPU-share limits and Docker is set
up, else processes. Container logs: `docker logs mw-unit-<node>--<worker>`. A worker's "Environment" (default
`base`) is for engines with their own dependencies: name the venv's Python (`COMPUTE_ENVIRONMENT_PYTHONS`) or image
(`COMPUTE_ENVIRONMENT_IMAGES`) for it on the node.

Training over several machines: set "Distributed training" to DDP or FSDP and "Nodes" to the number of machines. The
platform runs the step on one worker on each of that many nodes at once (it waits until they are all free), fills in
each machine's rank and the address of the first one, and keeps the first one's result; you do not set "This node's
rank" or the master address yourself. If one machine fails, the whole step fails (and its retries run it again on a
fresh set). Set `ARTIFACT_STORE=s3` so the result is stored where every machine can reach it, and `MW_NODE_ADDRESS` on a
node whose address towards Redis is not the one the others should use.

Preprocessing on Spark: install the `modelwright-spark` plugin (see "Data-pipeline frameworks" below; without it the
Preprocess and Featurize steps have no "Engine" choice), then set the Preprocess step's "Engine" to PySpark. The same cleaning, filters, deduplication,
chunking and splits run as Spark jobs and write the same files (near duplicates and the held-out pick can differ slightly
from the single-process engine; `stats.json` names the engine). It needs PySpark and Java 17+ where the step runs: with
`ORCHESTRATION_BACKEND=shared_memory` it runs only on workers whose "Environment" is `spark` (a venv with the plugin
installed, or the image built with `--build-arg ENGINE_EXTRA=spark --build-context plugins=../plugins`). "Spark cores" and "Spark driver
memory" size the local Spark inside the worker; to use a Spark cluster instead, set `SPARK_MASTER_URL`
(e.g. `spark://head:7077`) and any `SPARK_CONF` entries in the `.env` of the machines that run the step (shown under
Settings > Machines as "Spark cluster" and "Spark settings"). The cluster's executors must
read the input at the same path.

## Classroom and federated learning

`/classroom` (the Classroom plugin) is the course of the current project: an instructor (maintainer or above) sets it up, enrols students and
adds assignments; a student's run is linked to an assignment (`PUT /classroom/assignments/{id}/submission`) and its
metric is read from the run. `/federated` (the Federated learning plugin) trains one model over simulated sites inside the server (FedAvg or FedProx,
client sampling, optional update clipping and noise); each site's data is synthetic, and secure aggregation is only a
flag (see ISS-0485).

## Connecting steps on the canvas

Each step card has a dot on its left edge (input) and one on its right (output). Drag from the right dot of one step to the
left dot of another to draw an arrow: the second step then reads the first step's output. If the arrow is not allowed, the
canvas says why: a step cannot feed itself, an arrow cannot be repeated or close a loop, the output must be a kind the other
step accepts (for example a model for Deploy, data for Preprocess), and nothing changes while a run is active. In a saved
pipeline the arrow is kept when you save. To remove an arrow in a saved pipeline, click it and press Delete; in an unsaved
pipeline the arrow is the step's input, so clear that input in the step's settings.

## Saving a pipeline

**Run** on a new canvas saves it to the project first, so it is listed under **Pipeline Canvas** while it runs, with its
latest run beside it. Its name is its steps; change it there with **Rename…**. Running the same canvas again after a
change updates that pipeline and keeps the earlier revision. **Save** on the canvas names it, before or after a run. Steps
you added but have not run or saved are kept in this browser; the Pipelines list shows a link back to them.

**Run** on a saved pipeline starts it directly and opens the run's log. Changes you have not saved are saved first, as a new
revision, so the run and the pipeline match. Your unsaved canvas is not touched.

## Pipeline page

Saved pipelines → **Details** (or the command palette, *Pipelines*) opens one page for a pipeline: its revisions, the recipes its steps name and the revision each pins, its runs with the revision and recipe each used, the sweeps of those recipes, the automations that start or watch it, and the files its newest run wrote with their status.

A sweep can run a saved pipeline: pick it in **New sweep** (optional). Each trial then runs that pipeline at the revision the sweep started on; the training step that names the sweep's recipe takes the trial's values in place of the recipe's for those settings, and every other step runs as saved. Settings a step takes from its recipe show as locked in the canvas inspector.

A recipe can also hold settings for other stages (the **Other stages** panel on the recipe screen). A step of that stage that names the recipe takes them when the pipeline runs, so one recipe configures preprocessing, training and evaluation together; the recipe check reports a step whose stage the recipe holds nothing for. Give a step id when adding an entry to set one step only; it wins over the entry for the whole stage type.

An automation can watch a deployment's model: **Model inputs changed** fires when its dataset, tokenizer or normalization changed since it was made (at *Invalid* only for breaking changes, at *Stale* for any change), once for each set of changed inputs. Pair it with **Run pipeline** to retrain.

A **Featurize** step on tabular data fits the mean and standard deviation of the feature columns on the train split and writes them as a file; a graph **Training** step reads it ("Fitted feature statistics"), otherwise it fits them itself.

## Joining two inputs in a data pipeline

The **Join** step matches the rows of two inputs on key columns, for example people and their cities on `city_id`,
and puts their columns side by side. The first input you connect is the first side; the canvas labels the two
connections **first input** and **second input**. To swap them, delete the first connection and draw it again. Choose
**Keep: Every row of the first input** to keep its rows without a match. Key values compare as numbers when they are numbers (`1` matches
`1.0`). A row with several matches gives one row per match. A column of the second input that the first also has gets
the suffix `_2`.

## Kinds of rows in a data pipeline

Some data-pipeline steps are for one kind of rows. An image folder gives image rows, and a table file gives table or text
rows. Image steps (remove bad files, labels from CSV, resize, crop, augment) take only image rows, and text steps (clean
text, filter texts, remove near duplicates, chunk text) take only text rows: they work on one text column (`text` by
default) and clean the way the Preprocess stage does. With the Spark plugin and Framework: Apache Spark, clean, filter
and near duplicates run on Spark (chunk text stays on the built-in engine). Steps such as filter,
select, sort, split and write work on any rows. The palette shows a step's kinds next to its name, and dims the steps
that do not fit the rows of the selected step. Connecting a step to rows it is not for is refused, with the reason.
Steps whose rows are not known in advance, such as a generator, are never refused.

To clean a web crawl, install the `modelwright-web-text` plugin (`cd backend && uv sync --extra cpu --extra
plugin-web-text`, with your other extras, then restart). It adds a **WARC file** source, **Extract text** (the main text of each
HTML page), **Detect language** (fastText; the model, under 1 MB, is downloaded once into `var/models/fasttext/`) and
**Tokenize** (a Hugging Face tokenizer or a `tokenizer.json`). A typical pipeline is: WARC file → Filter by domain →
Extract text → Filter texts → Detect language → Remove near duplicates → Tokenize → Write dataset.

**Filter by domain** (built in) drops the rows whose URL column (`url` by default) is on a list of domains, such as a
blacklist, or keeps only those. A domain covers its subdomains. Type the domains (separated by commas or spaces), or
give a file with one domain per line (`#` starts a comment), as public blacklists such as UT1's are published; the
file must be under `var/` or a folder in `INPUT_PATH_ROOTS`.

## Data-pipeline frameworks

A data pipeline's table steps run on the framework chosen in the editor's **Framework** menu. A default install
offers the built-in engine and pandas. Two optional plugins add more:

- **Polars** (`plugins/modelwright-polars`): fast columnar frames on one machine.
- **Apache Spark** (`plugins/modelwright-spark`): local mode, or the cluster in `SPARK_MASTER_URL`. Needs Java 17 or later.
  The same plugin adds the PySpark engine of the Preprocess step and of the Featurize step for image-caption data.

To add one, run `cd backend && uv sync --extra cpu --extra plugin-polars` (or `plugin-spark`, with your other
extras) and restart the backend. Keep the plugin's extra in later syncs: a sync without it removes the plugin. In
Docker, list it in the `PLUGINS` build argument (`docs/DEPLOYMENT.md`). The plugin then shows on the **Plugins** page,
and disabling it there removes the framework. Each plugin's README lists its steps and limits.

With Apache Spark, the **One plan** box next to the Framework menu makes builds run consecutive Spark steps as one
Spark plan: the rows enter Spark once and leave once, instead of passing through the backend after every step. Previews
still run step by step. In a built dataset's step figures, the steps before the last of each run have no row counts.
Fill missing values always runs on its own.

The editor's **Code** view shows the pipeline as a script for the chosen framework: plain Python, pandas, Polars or
PySpark code for each table step, in run order. It follows your edits before you save. Steps the framework does not run
(sources, image steps, splits, outputs) show as comments with their settings, and `...` stands for their rows, so
the script is a starting point to copy and complete, not a file Modelwright runs. The code follows the steps' rules for
usual data; each step's description gives the exact rules.

## Plugins

Some features are plugins you add when you need them. **Workspace settings > Plugins** has two lists side by side:
**Installed**, with a switch that turns each plugin on or off, and **Available to install**, with the others that ship with
Modelwright. Click a plugin to see what it adds, what it needs and where it came from.

An admin clicks **Install** and confirms; when it is done the plugin is on and its stages, steps and guided projects are there, without a restart. The server may download packages, so it needs the
internet for plugins with extra ones (Polars, Spark, Web text). Spark also needs Java 17 or later on the server.

**Uninstall**, beside the switch and in the plugin's info, takes a plugin away and moves it back to **Available to install**.
What you made with it (models, datasets, runs) is kept, and installing it again brings its stages and steps back. A plugin
another one needs cannot be uninstalled first. To stop using a plugin for a while, turn its switch off instead.

A plugin installed here is a copy. After Modelwright itself is updated, an old copy shows **Update available**: click
**Update** to replace it with the one that comes with the new version. Its switch and approvals stay as they were, and
the old copy keeps running if the update fails. Plugins that are part of the server are updated with it.

If something fails here, the reason appears at the bottom of the window, wherever you have scrolled, and stays until you
close it. If an installation fails, nothing changes; the reason also stays in the plugin's row, and you can try again. The plugin's info has the
command for the operator under "Install it by hand", for example when installing from the screen is turned off (`PLUGINS_INSTALL=false`).

Steps that run on another machine need the plugin there too: a worker that shares the server's runtime folder finds it
by itself, any other needs it installed by hand.

**ONNX export** is a plugin too. Install **ONNX** to export Model Studio models to ONNX (the Optimization step, or Export
on the Models screen) and to evaluate or deploy models that were exported. Without it, the option is greyed out and says
which plugin to install, and a saved pipeline that uses it stops with the same message.

**Graph networks** brings data of nodes and links: the Graph data type, its Model Studio components and templates, the
sample "Rings, trees and communities" and the guided project "Lights out". Without it, a saved model graph that uses one of
its components says which plugin to install. Models you have already trained keep working.

**Point clouds** brings 3D shapes given as lists of points: the Point cloud data type of the Featurize step and the Model
Studio components that read points.

**Time series** brings values measured over time: the Time series data type, the TCN forecaster of Model Studio, the
"Time series" start of a new project and the sample "Power demand". Without it that start is greyed out with the reason.
Forecasters you have already trained keep working.

**Audio** brings sound: the Audio and Audio and transcript data types, and starter models, pipeline templates and samples
for keyword spotting, speech recognition, speech, sound effects, music, and clips written with their sound. Without it, the
forms and the templates that need it say so. Models you have already trained keep working.

**Video** brings clips: the Video and Video and caption data types, starter models, pipeline templates and samples that
recognise, make, restore, edit and continue clips, and the guided projects Forest camera, Storm watch and Deep-sea film.
The template Joint audio and video needs both plugins, Audio and Video.

**Vision** brings fine-tuning of pretrained vision-language models, the Image and boxes data type, starter models that write
captions or answer questions about pictures, the sample Captioned shapes and the guided project Street eyes. Plain pictures,
and pictures with captions as data for your own graphs, need no plugin.

**Generative models** brings models that make pictures: the training tasks GAN, VAE, Diffusion, Flow matching, Tokenizer,
Token generation and Multimodal tokens, their Model Studio components and starter models, the templates Image generation,
Unified autoregressive, Unified diffusion and Multimodal masked generator with their samples, and the guided project Galaxy
painter. The Audio and Video plugins need it: installing one of them installs it too, and it cannot be switched off while
one of them is on. Models you have already trained keep working.

**Language-model tuning** brings the Fine-tuning methods that learn from preferences and rewards (DPO to RLOO), the QLoRA
strategy, the data steps Judge answers and Filter answer pairs, and the templates Preference tuning (DPO), RLHF with PPO and
Correct answers with GRPO with their samples. Fine-tuning on example texts, with LoRA, the full model or a learned prompt,
needs no plugin.

**Site scrapers** brings sources of the Data collection step: Wikipedia, arXiv, Project Gutenberg, Open Library, and images
with captions. The web crawler and the Hugging Face Hub need no plugin. A pipeline that names a source of this plugin says
so when it runs without it.

**Dataset hubs** adds Kaggle and OpenML to the Data sources screen. Without it they are listed there as a plugin to install.
Kaggle needs a project secret with the value `USERNAME:API_KEY`.

**Labeling** is the tool behind the Labeling screen. Without it the screen says so; tasks and annotations you made are kept.

**Federated learning** runs the jobs of the Federated screen. Without it the screen says so; jobs and their rounds are kept.

**Classroom** is the course behind the Classroom screen. Without it the screen says so; courses and submissions are kept.

**Automations** are the rules behind the Automations screen. Without it nothing fires: your automations are kept, and the
server's log says how many are waiting.

**Assistant** is the chat behind the button on every screen, and of the Pipeline Canvas and Model Studio. What it reads of your project is sent to the model you
choose, so it is not installed by default, also not by Compose. Without it the chat says so; conversations are kept.

**Data generation** adds the generators that use a model: rows learned from a real table, texts written by a language model,
images from prompts and speech. The generators that follow rules, and the checks on generated data, need no plugin.

**Clouds** adds what you pay a provider for: the deployment targets AWS SageMaker, Azure ML, Google Vertex AI and Hugging
Face Inference Endpoints, and GPU machines from Lambda Cloud and RunPod on the Compute screen. Without it they are listed
as unavailable, and deployments and machines made earlier stay listed but cannot be reached or deleted from here. Delete
the ones you no longer need before you turn it off: the provider keeps billing them. Docker, Kubernetes, SSH machines and
the S3, Google Cloud and Azure artifact stores need no plugin.

**Distributed** runs work on a cluster you already have: the steps on a Ray cluster (Settings, Execution, "Ray cluster"),
and the workers of a Kubernetes node as pods. The machines of the Ray cluster need the platform's backend; the machine that
runs a Kubernetes node's agent needs this plugin. Before you turn it off, choose another place to run steps if you use Ray:
the server does not start with a backend it does not have. Shared workers, and training on several GPUs or machines, need no
plugin.

**MLflow** copies every finished run to MLflow, for teams that compare their work there: one experiment per project, one
run per pipeline run, and under it one run per step with its settings, metrics and loss curves. Files are not copied. Set
`MLFLOW_TRACKING_URI` in `backend/.env` to your server; without it the runs go to the folder `mlruns` under the runtime
folder. The run history here is kept either way, and a run is not affected when MLflow cannot be reached.

**Fast serving** deploys language models with vLLM, which answers many requests at once on a GPU and speaks the OpenAI API.
In the Deployment step choose "vLLM (OpenAI-compatible API)" under *Serving*, turn on *Use GPUs* and set the memory limit to
8g or more. Programs written for OpenAI then work with `http://<endpoint>/v1` and the deployment's API key; chat needs a
model with a chat template. It takes text models only, not ones built in Model Studio, and runs on this machine or on
Kubernetes. The first deployment downloads about 12 GB.

**Boosting** adds XGBoost and LightGBM to the "Classical ML" components of Model Studio, for tables. Gradient boosting from
scikit-learn is there without it.

## Reinforcement learning (plugin)

Install **Reinforcement learning** on the Plugins screen (see [Plugins](#plugins)). It adds three environments:

- **Gridworld:** walk to the goal corner.
- **Rover world:** steer a rover to a target.
- **Gymnasium:** any Gymnasium environment by id. It is offered once Gymnasium is installed, for example with the
  plugin's `gymnasium` extra.

**Variation** (0 to 1) changes the world between episodes. In the gridworld it adds walls and slipping. In the rover
world it moves the start and the target and adds wind.

The **Record episodes** stage (palette group "From plugins") runs a policy and saves its episodes as a dataset. The
policy is the environment's scripted one, which knows the world, or random actions. On the Runs screen the step shows
the return of each episode, a table of the episodes and a replay of the first one that you can step through. To keep the
episodes for later runs, give them a name in **Save as dataset** (see [Episodes as datasets](#episodes-as-datasets)).

**Train policy** learns a policy with PPO (discrete or continuous actions), DQN (discrete actions) or SAC (continuous
actions) for a number of environment steps. The policy network is a Model Studio graph sized to the environment (an MLP; hidden units and
layers are advanced settings), saved with its weights. Its `graph.json` opens in Model Studio. The Runs screen
shows the return of each training episode. These are small runs for a CPU: the gridworld is learned in a few thousand
steps.

**Evaluate policy**, placed after Train policy, plays the policy on seeds it never trained on, at each of a list of
variations (for example `0, 0.5, 1`). It reports the mean return, the success rate and the episode length per
variation, with a chart, a table and a replay of an episode at the largest variation. A policy trained at variation
0 usually does worse at 1: that gap is what the stage is for. The report is also on the **Evaluation** screen, with the
results per condition and the change against the policy evaluated before it in the same environment; it can be exported
as a PDF.

**Learn from episodes** learns a policy offline from the episodes of a Record episodes step or a dataset of episodes, running no environment
while learning. Behaviour cloning copies the action taken in each observation. Conservative Q-learning (CQL, discrete
actions) learns from the rewards instead, so it can do better than the episodes: from a random walker's episodes it
finds the shortest way. Turn off "Only episodes that reached the end" for CQL, since the failed episodes teach it too. By default it keeps only the
episodes that reached the end; "Share of episodes to keep" keeps the best ones by return. Record episodes can also
play a trained policy (Policy: Trained) from a Train policy or Learn from episodes step before it.

The template gallery's **Agents** group has three ready pipelines, each with a sample project: Rover driver (PPO on
the rover, tested in wind), Grid escape (DQN on the gridworld, tested with walls) and Copy the expert (record a
scripted expert, clone it, evaluate the copy) and Learn from a wanderer (record a random walker, learn from it with
CQL). Each runs in under a minute on a CPU.

The guided project **Rover rescue** (on the start page, with the plugin installed) tells the story of a rover that has
to reach its charging pad by itself. You add Train policy and Evaluate policy, run them, watch the returns climb, and
find out how much wind it never felt costs it.

## Robot learning (plugin)

Install **Robot learning** on the Plugins screen (see [Plugins](#plugins)). The builder's "From
plugins" group gains two stages, and the robot it simulates is offered to the reinforcement learning stages too.

**The block pusher** is a two-joint arm seen from above. A red and a blue block and a green circle lie on a table; an
instruction such as "push the red block onto the circle" says which block goes there. It has two cameras: `top`
sees the whole table, `wrist` a close view around the arm's tip. Its settings change what evaluation tests: Object
spread (where things start), Light changes, and New phrasings of the instruction.

**Record demonstrations** runs the robot with a scripted policy (it succeeds) or random actions and keeps every
step: the instruction, the state (joint angles and positions), the action and a picture from each camera. The Runs
screen shows what the cameras see, a table of the episodes and a replay of the first.

**Import LeRobot dataset** reads a dataset in the LeRobot format (versions 2.0, 2.1 and 3.0) from a folder on the
server, such as one downloaded with `huggingface-cli download --repo-type dataset <name> --local-dir <folder>`. The
folder must lie under the runtime folder or `INPUT_PATH_ROOTS`. Pictures may be videos or stored in the Parquet
files; they are scaled to a small square (64 pixels by default), and you can keep only some cameras or every nth step.

Both make **demonstrations**: the same format whether recorded or imported. Give them a name in **Save as dataset** to
keep them for later runs (see [Episodes as datasets](#episodes-as-datasets)).

By default Record demonstrations adds a little noise to the actions the scripted robot carries out while keeping the
scripted actions as the labels ("Noise on carried-out actions"). The demonstrations then show how to recover from
small mistakes. A policy needs that, because its own small mistakes lead it to places a perfect demonstrator never
went: in our runs, behaviour cloning without the noise pushed the block home about 3 times in 10, and with it about
8 times in 10.

**Learn from demonstrations** trains a policy to do what the demonstrations did, from the cameras, the state and the
instruction (a bag of its words). Methods:

- **Behaviour cloning:** one action per step. The default; the quickest to train and, on this robot, the most
  reliable.
- **ACT:** a transformer reads the cameras' pictures as tokens and predicts a chunk of the next actions. The robot
  carries out part of each chunk (advanced: Actions per chunk, Actions carried out per chunk). The CVAE of the
  original is left out.
- **Diffusion Policy:** a chunk of actions is denoised from noise, conditioned on what the robot sees.
- **Flow matching:** a chunk of actions is carried from noise along straight lines.
- **Small VLA:** a vision-language-action model of our own: the cameras' pictures cut into patches, the
  instruction's words in order and the state are all tokens of one transformer, which predicts a chunk of actions.
  Unlike the others it reads the instruction as a sentence, so "red block to the green circle" and "green block to
  the red circle" differ. It has only seen the instructions in your demonstrations, so expect it to do worse on new
  phrasings: in our runs it succeeded about 6 times in 10 as demonstrated and 2 in 10 with new phrasings.

**Fine-tune SmolVLA** starts from a large pretrained model instead: SmolVLA, a vision-language-action model of 400
million numbers that has already seen many real robots. The half that sees and reads stays as published; the half that
acts (100 million numbers) learns your robot. It needs a GPU with about 6 GB free; on a CPU each step takes many
seconds. The first run downloads about 1 GB from the Hugging Face Hub, and each saved policy takes about 1 GB. Your
robot may have at most 32 state and 32 action numbers. In our runs on
100 demonstrations (an RTX A6000, 10 test episodes per condition) 2,000 steps took 6 minutes and succeeded 4 times in
10 as demonstrated; the default 8,000 took 20 minutes and succeeded 7 times in 10, 5 in 10 with new phrasings and 4 in
10 with the objects anywhere. Advanced settings name another SmolVLA on the Hub
(`hf://owner/name`).

**Learn world model** teaches the robot what its actions lead to instead of what to do. From one look it imagines the
next steps: the state, the reward and what each camera will show. To act, it imagines hundreds of short futures and
starts the best one, then looks again (*Steps planned ahead*; advanced: *Planned actions carried out*). It only
considers moves about as unusual as those in the demonstrations, because its predictions hold only there. The Runs
screen shows how far off its predictions are for each step ahead, on demonstrations it did not learn from, and a film
of what happened (above) next to what it imagined (below).

It needs demonstrations that also show things going wrong, so record with a lot of noise (0.8 rather than 0.3). In our
runs with 0.8, over 20 episodes per condition, it did about as well as behaviour cloning on the same demonstrations:
95% as demonstrated (behaviour cloning 100%), 65% with the objects anywhere (70%), 95% in changed light (95%) and 90%
with new phrasings (95%). With 0.3 planning did worse than copying. Imported datasets without rewards give it nothing
to plan for, so it then copies.

Observation chooses what the policy reads: the cameras and the whole state, the cameras and the joints only (the
honest choice for a real robot, which does not know where the objects are), or the state only.

**Evaluate robot policy** runs the policy in simulation from new seeds under the conditions you list: `seen` (as in
the demonstrations), `positions` (objects anywhere), `lighting` (changed light) and `phrasings` (instructions worded
in new ways). It reports the success rate, average return and mean steps per condition, with a replay of a failure, and
its report is on the **Evaluation** screen too. A policy learned
from a LeRobot dataset of a real robot cannot be evaluated here, since there is no simulation of that robot.

**Ready pipelines and the guided project.** The template gallery's **Robots** group has six ready pipelines:
Push the block (behaviour cloning), Action chunks (ACT), Diffusion Policy, Vision, language, action (the small
VLA), Imagine, then act (the world model), and Fine-tune SmolVLA. Each records 100 demonstrations, learns from them and evaluates the policy; all but the
last, which needs a GPU, also have a sample project. The
guided project **Robot apprentice** walks you through adding the three stages yourself, running them and finding the
conditions the arm copes with worst.

## Physics (plugin)

Install **Scientific machine learning** on the Plugins screen (see [Plugins](#plugins)). The builder's "From plugins" group
gains five stages for scientific machine learning. None needs a dataset.

**Simulate physics** solves a system from many starts with a small solver: heat in a plate or a rod, a wave on a string,
Burgers' equation (a wave that steepens), a pendulum or a double pendulum. Measurement noise makes the data look
measured. Coefficients such as `alpha=0.1` change the system.

**Solve an equation** trains a physics-informed network. Its loss is how far the network's own derivatives are from
obeying the equation, so it needs no examples. Choose a built-in problem or type your own equation for `u`:

- derivatives are written `u_t`, `u_x`, `u_xx`, `u_xy`; for example `u_t = alpha*u_xx` or `u_xx + u_yy = -1`;
- you can use `+ - * / **`, `sin cos tan tanh exp log sqrt abs`, `pi`, the coordinates x, y and t, and coefficients you
  name (advanced: Coefficients);
- say where it holds (`x=0..1, t=0..2`), what `u` is at the edges and, with t, at the start.

A mistake in an equation is reported when the pipeline is checked. After a Simulate physics step the stage learns that
step's first case instead, and can **find unknown coefficients** from its noisy measurements: give each a first guess,
such as `alpha=0.2`. In our runs it found 0.049 for a true 0.05 with 5 % noise.

The same training is a task of the ordinary Training step, **Physics-informed (solve an equation)**, for a Model Studio
graph of your own: one input `[B, coordinates]`, one output `[B, 1]`, smooth activations (Tanh, GELU, SiLU; not ReLU),
with a Simulate physics step before it. Program settings: `points`, `conditions` (exact or learned),
`condition_weight`, `data_weight`, `unknown` (`alpha:0.2|c:1`).

**Learn a simulator** learns a neural operator from simulated fields: a network that carries any field a moment further.
FNO works on frequencies and also runs on finer grids than it saw; DeepONet is tied to its grid.

**Learn the laws of motion** learns from pendulum recordings: a Hamiltonian network (keeps the energy, so only for
undamped systems), a neural ODE, or SINDy, which finds an equation you can read. SINDy drops terms smaller than the
threshold; raise it when the equation has too many terms.

**Evaluate physics model** compares any of these with the solver on new starts: the error after one moment, at the end
of the learned time and several times beyond it, how far each step is from what the equation says, a pendulum's energy,
and the speed against the solver. The built-in solvers are small and fast, so a network is not always the faster one.
The Evaluation step gives the same numbers for these models.

**Ready pipelines and the guided project.** The template gallery's **Physics** group has Heat flow in a plate, Mystery
metal, A learned simulator (FNO), A pendulum that keeps its energy and Find the equation; each also has a sample
project. The guided project **Mystery metal** has you identify a metal from noisy pictures of how it cools.

## Scoring predictions made elsewhere

Add an **Evaluation** step, turn on **Score a predictions file** and give it a JSON lines file (or a JSON list) as the dataset. Every
row is of one kind, told by its fields:

| Kind | A row | Scores |
|---|---|---|
| Text | `{"prediction": "a cat", "reference": ["a cat", "one cat"]}` | ROUGE-1, ROUGE-2, ROUGE-L, BLEU, exact match |
| Classes | `{"scores": {"cat": 0.9, "dog": 0.1}, "reference": "cat"}` | accuracy, precision, recall, F1, average precision |
| Ranking | `{"ranked": ["d3", "d1"], "relevant": ["d1"]}` (or `{"d1": 3}` for graded relevance) | NDCG@k, MAP, MRR, recall@k, precision@k (k is *Ranking cut-off*) |
| Boxes | `{"prediction": [{"label": "cat", "bbox": [x, y, w, h], "score": 0.8}], "reference": [{"label": "cat", "bbox": [x, y, w, h]}]}`, one image a row | mAP at IoU 0.5 and 0.5–0.95, box IoU |
| Masks | `{"predicted_mask": "made/a.png", "reference_mask": "true/a.png"}` | mean IoU, Dice, pixel accuracy |

**Benchmarks.** Choose a *Benchmark* (GSM8K, MMLU, ARC, HellaSwag, PIQA, WinoGrande, BoolQ, OpenBookQA, TruthfulQA) and
connect only a language model: the step runs it with `lm-eval` and reports the **benchmark score**. *Benchmark
questions* is how many to ask (100 by default; 0 = all, which is the only score comparable with published ones). The
questions are downloaded from the Hugging Face Hub the first time. It needs the Language-model tuning plugin.

**A judge model.** Set *Judge model* (a Hugging Face name or a folder) and what it should look for, and a language model
rates each answer from 0 to 1 (**judge score**). It judges a language model's answers to your *sample prompts* (at most
100), or a predictions file of `{"prompt": …, "prediction": …}` rows; where the rows also have a `reference`, it reports
how often the answer beats it (**judge: beats the reference**). It needs the Language-model tuning plugin. A judge is
one model's opinion: compare runs scored by the same judge and criteria.

A **folder** with a `generated/` and a `reference/` folder of pictures is scored by **FID** (lower is better). A GAN,
diffusion or flow-matching model that draws pictures without a condition can also be evaluated directly: connect it and
a folder of real pictures, and it draws as many pictures as there are real ones (at most 1000). FID needs the Generative
plugin; the first use downloads the Inception weights (about 95 MB).

A mask is a single-channel image whose pixel values are class numbers (255 = not scored), in a folder beside the file.
Pass criteria work as usual, for example `box_map_50 >= 0.6` or `rouge_l >= 0.4`.

## Importing files from connected storage

Open **Data → Sources**, choose **Add Connection…**, pick **Amazon S3**, **Hugging Face bucket** or a local folder, and enter the location (`s3://bucket/prefix`, `hf://buckets/<namespace>/<name>` with an optional folder after it, or an absolute folder under the data or input folders). The row shows whether the connection works. For S3 the server's endpoint and keys are used unless you name a secret that holds `ACCESS_KEY_ID:SECRET_ACCESS_KEY` (allowed for data collection). A Hugging Face bucket is read without logging in, which works for a public bucket; for a private one name a secret that holds a Hugging Face access token (the server's own token is never used for a connection).

Click a connected row to browse it: open folders, tick the files and folders you want (the ticks stay while you move between folders), and choose **Import…**. Folders are copied whole and keep their layout; one ticked file becomes a one-file dataset. Choose a new name, or add the picks as a new version of a dataset; a version holds exactly what you picked that time. The whole selection must fit the dataset size limit, which is checked before anything is downloaded, and the job can be stopped from Jobs. Browsing and importing need the write role, because they read through the connection's stored credentials. Google Cloud Storage and Azure Blob connections are browsed the same way; the server needs their SDKs (`uv sync --extra cloud-storage`), and says so when they are missing.

## Where a dataset, model or deployment comes from

The pages of a dataset, a run, a model and a deployment show what the object is connected to, always in the same order:
data, model graph, run, model, deployment. The object you are on is highlighted; click another to open its page. A model
that is not registered is named after the run that made it and opens on the Lineage screen, which has the full history.
Each stage lists up to three objects; "and 4 more" opens the Lineage screen too. Nothing shows until a run has used the
object.

## Dataset statistics

Open **Datasets**, pick a dataset and choose **Statistics**. What you see depends on the kind of data:

- **Tables and time series (CSV, Parquet):** an overview (rows, columns, duplicate rows, gaps), a type for every column (number, category, yes/no, time, ID, text), missing values, minimum, maximum, mean and outliers per number column, the most common values of a category column, and a correlation grid. A time series (a CSV whose first column is named `timestamp`, `time`, `datetime`, `ts` or `date`) also shows its time range, step, gaps and duplicate or unsorted times, and for each series its trend, seasonality, whether it is stationary (augmented Dickey-Fuller test at 5%) and how many anomalies it has.
- **Text (JSONL, JSON, TXT):** the text field, record lengths, an estimate of the tokens (characters divided by four; the real count depends on the tokenizer), how many records are over common context lengths, exact and near-duplicate texts, the script and a language guess, and the most common words.
- **Images:** class balance, image sizes and brightness.

**Target column.** On a table or time series, pick the column a model should predict under *Target column* and press **Save** (it needs the developer role). Classification targets then show their class balance, with a warning when one class is five times larger than another; regression targets show their distribution. Either way you get a baseline score from a small random forest on held-out rows (the most recent rows for a time series), the features that matter most, and a warning for any column that predicts the target almost perfectly on its own, which usually means it is derived from the target. The setting belongs to that version of the dataset; **Clear** removes it.

The profile reads at most the first 200,000 rows or 100,000 records and says so when it did.

## Episodes as datasets

What an agent or a robot did is a dataset of its own type on the **Datasets** screen: **Episodes** (observation, action,
reward) or **Demonstrations** (the same with camera pictures and an instruction).

- **Making one:** fill *Save as dataset* in a Record episodes, Record demonstrations or Import LeRobot dataset step. The
  same name again makes the next version. A ZIP of such a folder can be uploaded too.
- **Looking at it:** the preview lists the episodes with their return, length and whether they reached the end. Pick one
  to step through its pictures, actions and rewards. **Statistics** charts returns and lengths, and **Quality** counts
  unfinished, duplicate and empty episodes.
- **Learning from it:** press **Use in Pipeline**, or choose the dataset in the *Episodes* or *Demonstrations* field of
  the learning step. The step's plugin (**Reinforcement learning** or **Robotics**) must be switched on.

## Image-caption data and vision-language models

Fine-tuning a vision-language model needs the **Vision** plugin (see [Plugins](#plugins)); preparing the data does not.

Collect pairs with a **Data collection** step whose only scraper is **Image-caption pairs** (from the **Site scrapers** plugin): it searches Wikimedia Commons for the topic (every file states its licence), or reads the pages you list under *Pages to read images from* (captions come from `figcaption` or `alt` text). It follows `robots.txt`, skips pages and images that say `noai`/`noimageai`, keeps only jpeg, png and webp within the size limits, drops duplicates, and keeps items with no stated licence only if you tick *Keep images with no stated licence*. Collecting images raises copyright and privacy questions the platform cannot settle for you; the licensed Commons source is the safe default. *Safety filter* **NSFW classifier** also runs a Hub model on every image and stops the run if it cannot load. The step's output is an image-caption dataset.

Import an image dataset from the Hub with a caption column (**Data → Sources**, the import's `caption_column`; a licence that is not clearly open needs `accept_license`), or lay out a folder yourself: `images/` plus `manifest.jsonl` with one `{"image": "images/a.jpg", "caption": "..."}` per line. Video-and-caption (`videos/`), audio-and-transcript (`audio/`, field `transcript`) and image-and-boxes (`images/` plus `annotations.jsonl`) datasets use the same idea.

1. Add a **Featurize** step, set *Data type* to **Image and caption**. It drops rows with a missing or unreadable image or an empty caption, shortens long captions, removes duplicates, scales large images down and assigns a validation split by image. The summary says how many rows were dropped and why. For a very large manifest set *Engine* to **PySpark**: the same cleaning runs as Spark jobs (a local Spark in the worker, or the Spark cluster set in the settings) and writes the same output; it needs the `spark` extra and Java, and runs on units of the spark environment.
2. Add a **Training** step: *Data type* **Image and caption**, *Model family* **Vision-language model**, and a pretrained model (a Hub id such as `HuggingFaceTB/SmolVLM-256M-Instruct`, or a folder). The vision encoder stays frozen; LoRA adapters train the language side and, by default, the projector. The loss counts only the caption. Stop and resume work as for language models.
3. Pick the GPUs with `CUDA_VISIBLE_DEVICES` when you start the backend or the worker. On the CPU a small model trains, slowly.
4. To use several GPUs of one machine, set *Distributed training* to **DDP** and *Processes on this node* to the number of GPUs (for example `CUDA_VISIBLE_DEVICES=1,2` and 2 processes). *Batch size* is per GPU. **FSDP** shards the model and **DeepSpeed** (ZeRO stage 1 or 2, needs the `deepspeed` extra) shards the optimizer state and gradients; both write checkpoints (*Checkpoint every N steps*, and when you stop the run) and resume from them with *Resume from*, which must name the same output folder and use the same strategy; a DeepSpeed run also needs the same number of processes. Every process must reach the output folder. Both save the final whole model. For several machines set *Nodes* and run the same step on each, as in the language-model guide above. If the run hangs at the start, the GPUs may not talk to each other directly: start the backend with `NCCL_P2P_DISABLE=1`. A small model gains little from a second GPU; it pays off for bigger models and batches.

Add an **Evaluation** step to score the model (BLEU-4, CIDEr, perplexity, exact match; the wrong captions are listed first). **Deployment** builds a model server with `/caption` (an image and an optional prompt), and the Try-it panel shows an image and prompt box for it. **Batch inference** captions a folder of images.

**Several inputs per example (multimodal).** A dataset folder with `multimodal.jsonl` holds examples of typed parts and a target: `{"parts": [{"type": "image", "file": "images/a.jpg"}, {"type": "audio", "file": "audio/q.wav"}, {"type": "text", "text": "What is said?"}], "target": "the red door"}`, with the files under `images/` and `audio/`. Upload it as a dataset (it shows as *Multimodal examples*) and add a **Featurize** step with *Data type* **Image, audio and text parts**: images are scaled and stored once, audio clips over *Longest clip* are dropped, text and targets are cleaned, and a row with an unusable part is dropped and counted. A **Training** step with the same data type and the vision-language model family trains on the rows that have one image and any text parts: the text parts are that row's question and the target is the answer. Rows with an audio part cannot be trained on yet (no audio model is built): the Training step names the first one, and setting *Rows kept* to **One image and text** in Featurize drops them. The Evaluation step scores each (image, question) pair.

**The Hugging Face Hub.** To keep a model on the Hub, add a **Release** step after Training and fill *Also publish to the Hugging Face Hub* with `owner/name` (the repository is created private unless you untick *Private Hub repository*). Put a token with write access on the Secrets screen and give its name as *Hub token* (`secret://HF_TOKEN`). To store a dataset, add a **Publish dataset** step after the data step (or any step that produces a dataset) with the repository name and the same *Hub token*; it is private unless you untick *Private repository*. To use a model that lives on the Hub, type `hf://owner/name` (optionally `@revision`) as the model of an Evaluation, Batch inference, Optimization or Deployment step: it is downloaded to `var/models/hub/` at the commit the revision points to, and the run records that commit (in the step's result) so you can tell later exactly which version it used. A private repository needs the same *Hub token* field.

## Teaching a language model from preferences and rewards

The **Fine-tuning** step has a **Method**. *SFT* learns from example texts; the others start from a model that already writes text and need the **Language-model tuning** plugin (see [Plugins](#plugins)).

| Method | Learns from | Rows in the dataset |
|---|---|---|
| DPO, IPO, SimPO, ORPO | which of two answers is better | `prompt`, `chosen`, `rejected` |
| KTO | single answers marked good or bad | `prompt`, `completion`, `label` (or the pairs above) |
| Reward model | pairs; writes a model that scores answers | `prompt`, `chosen`, `rejected` |
| PPO, GRPO, Dr. GRPO, GSPO, RLOO | a reward for answers the model writes during training | `prompt`, and `answer` when the reward is *matches the answer* |

`prompt`, `chosen` and `rejected` are texts or lists of chat messages. The step's form shows only the settings the chosen method uses.

**Where the reward comes from.** *Matches the answer* gives 1 when the final answer equals the row's `answer` (maths, short facts). *Reward model* scores with a model trained by an earlier step. *AI judge* asks a language model whether the answer meets your criteria.

**RLHF** is three Fine-tuning steps: SFT, then *Reward model* on people's preferences, then *PPO*. Connect both earlier steps to the PPO step: it starts from the first one's model and takes its reward from the second.

**RLAIF** replaces people with a model. In a data pipeline, **Judge answers** compares two answer columns, in both orders so the position does not matter, and writes `chosen`, `rejected` and `margin` (how sure it was). **Filter answer pairs** drops equal, uncertain or lopsided pairs. **Join columns into text** builds SFT texts from columns.

Watch the mean reward, and the KL (how far the model has moved from its start): a reward that rises while the KL runs away usually means the model found a trick. Raise *Preference strength* to hold it closer. The sampling methods need a GPU for models of useful size. These methods train on one device and write no checkpoints; stopping keeps the model trained so far.

## Fine-tuning with little memory

The Fine-tuning step's *Strategy* says what is trained. With the SFT method you can pick:

| Strategy | What trains | Good for |
|---|---|---|
| LoRA | small layers beside the attention, merged into the model at the end | the usual choice |
| QLoRA | the same, with the model held in 4 bits meanwhile | a model that hardly fits in memory; needs the **Language-model tuning** plugin |
| Prompt tuning, prefix tuning | a few learned words, or context in every layer; the model stays as it is | small steering of a good model |
| Full | everything | a small model or a lot of data |

Under the advanced settings, *Save memory (gradient checkpointing)* needs much less memory for slower steps, and *Open a
block every N steps* makes a full fine-tune start with the last layers. A model with a learned prompt can be evaluated and
deployed, but not optimized or trained further.

## Sample projects

The welcome page (help menu → **Getting started**) offers a sample project for every kind of data. Each makes its own data on the server, a model sized for it and a pipeline that is ready to run; the text, table and image ones also have a saved data pipeline that cleans the data (open **Data pipelines** in the new project).

| Sample | Data | What it teaches | A run on a laptop CPU |
|---|---|---|---|
| Shapes, House prices, Tiny stories | images, table, text | classify, predict a number, write text | minutes |
| Power demand (Time series plugin), Low and high tones (Audio plugin) | series, audio | forecast the next hour, tell sounds apart | under a minute |
| Friendly answers (Language-model tuning plugin) | preferences | DPO: rude answers disappear | about a minute |
| Friendly answers, by reward (same plugin) | preferences | RLHF: example answers, reward model, PPO | about 2 minutes |
| Sums (same plugin) | questions with answers | GRPO: right answers rise from about 1 in 5 to 3 in 4 | about 3 minutes |
| Date formats | text pairs | an encoder-decoder rewrites text | about 7 minutes; 99 of 100 dates come out right |
| Shape painter (Generative models plugin) | images | a diffusion Transformer draws rough shapes from noise | about 7 minutes; watch the pictures on the run page |
| Captioned shapes (Vision plugin) | images and text | fine-tune SmolVLM to describe pictures | needs a download; a GPU is advised |
| Moving balls (Video plugin) | video | a 3D CNN sees which way things move | under a minute |
| Captioned clips (Video plugin) | video and text | check and split the data (no training yet) | seconds |
| Rings, trees and communities (Graph networks plugin) | graphs | tell networks apart by their structure | under a minute |

The same pipelines are in the **Templates** gallery, for your own data. Try *Friendly answers, by reward* again with *Preference strength* at 0.1 instead of 0.3: the reward still rises, but the model has learned to please the reward model ("Sure. A A A") and no longer writes sentences.

## Teaching a small model with a large one

A small model often learns more from a good large model than from the labels alone. Train the large one first, then add a
second Train step after it with a smaller graph for the same data, and set *Learn from a teacher*:

- **Match a trained model's answers**: the usual choice. The teacher is the model of the earlier step, or one you pick under
  *Teacher model*. It must know the same classes. This also helps when some labels are wrong.
- **Match a trained model's layer**: write the ids of two nodes in Model Studio, for example `block2:block4`.
- **Match an average of itself**: needs no other model.

*Weight of the teacher* says how much the teacher counts against the labels. This works for Model Studio graphs that sort
into classes or predict numbers.

## Pictures from a model in training

A run that trains an image generator (GAN, diffusion, flow matching) or a VAE, with the **Generative models** plugin, shows **Generated pictures** on its page: a grid the model made at five points of the training, the last one by the finished model. The grids start from the same noise, so you see the same pictures getting better; go back through them with the step buttons. For a VAE the first row is real pictures and the second what the model rebuilt from them. The files are in the model's `pictures` folder.

A short training shows only the last grid when it ends within one epoch, and a model trained with FSDP makes none.

## Demo data

To see every screen with data before you have your own, fill the database with the demo project:

```bash
cd backend && uv run python -m backend.seed            # about a minute on a CPU; safe to repeat
cd backend && uv run python -m backend.seed --deploy   # also deploys, monitors and rolls out (Docker, minutes)
```

It creates **Demo project** with real records: a generated shapes dataset, pipeline runs of a small classifier
(completed, one failed, one stopped with its checkpoint), the registered model with versions, card, evaluations and an
ONNX export, batch predictions, a data pipeline build, a stopped sweep, labels, team members, an invite, API tokens,
placeholder secrets and the audit events of all of it. Nothing in it runs or serves until you start it; without
`--deploy` the Deployments and Monitoring screens stay empty.

To have the API do this by itself when it starts on an empty database (no project but the default one), set
`SEED_DEMO_ON_FIRST_START=true` in `backend/.env`. It is off by default.

**Seeding the Docker Compose stack.** Run the command inside the running `backend` container; it shares `var/` and the
environment (Redis, object store, deploy runner) with the API:

```bash
docker compose exec backend python -m backend.seed            # add --deploy for the Docker deployment too
```

The seed starts its own copy of the app for the duration of the command, next to the running API. The run history
database (`var/runs.db`, SQLite) is opened by both processes; it uses WAL and a 30 s busy timeout, so they take turns
and nothing needs stopping. Leave `ORCHESTRATION_BACKEND` as the container has it (`shared_memory`): the demo's
training runs then go to the `worker` services, so keep at least one running (`docker compose up -d --scale worker=2`).
Set `-e ORCHESTRATION_BACKEND=local` only when no worker is up (the runs then train inside the seed process, in the
backend container). A seed that fails halfway removes the project and the users, invites and tokens it made, so you can
just run it again; users left by an older failed run are reused. If it stops with `503 Run history is unavailable`,
read the reason in the line `Run store unavailable, run history will not survive a restart: ...` of
`docker compose logs backend` or the seed's own output.
