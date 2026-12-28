# modelwright-spark

A Modelwright plugin that adds **Apache Spark** to the platform. A default Modelwright install does not include
PySpark, and without this plugin nothing offers Spark. The plugin adds:

- the data-pipeline framework **Apache Spark**;
- the **PySpark** engine of the Preprocess step (text);
- the **PySpark** engine of the Featurize step for image-caption data.

## Install

On the Plugins screen, under "Available to install", or by hand:

Install the plugin into the backend's environment. It needs Java 17 or later on the machine.

```bash
cd backend
uv sync --extra cpu --extra plugin-spark      # pulls in PySpark
```

The backend's `plugin-spark` extra installs the plugin from this folder (editable). Keep the extra in every later
`uv sync`, with your other extras; a sync without it removes the plugin. In Docker, name it in the image's `PLUGINS`
build argument (see `docs/DEPLOYMENT.md`).

Restart the backend. The plugin has no permissions to approve, so it loads at start-up and shows on the **Plugins**
page. Disabling it there removes the framework. If Java is missing, the plugin shows as failed, with the reason.

## Use

**Preprocess and Featurize steps:** set the step's **Engine** to PySpark. The same cleaning runs as Spark jobs and
writes the same files. **Spark cores** and **Spark driver memory** size a local Spark. With
`ORCHESTRATION_BACKEND=shared_memory`, these steps run only on workers of the `spark` environment, so install the
plugin there too. That means a venv with the plugin in `COMPUTE_ENVIRONMENT_PYTHONS`, or the image below in
`COMPUTE_ENVIRONMENT_IMAGES`.

**Data pipelines:** in a data pipeline, choose **Framework: Apache Spark**. These table steps run on Spark: filter rows, select columns,
remove duplicate rows, drop and fill missing values, rename columns, sort rows and convert a column's type. So do the
text steps clean text, filter texts and remove near duplicates: they call the platform's own text functions on Spark's
executors, and near duplicates use the banded MinHash of the PySpark Preprocess engine. Sources, image steps, split
into chunks, split and output run on the built-in engine.
The editor's **Code** view shows these steps as PySpark code.

**One plan (builds):** tick **One plan** next to the Framework menu, and a build runs each run of consecutive Spark
steps as one Spark plan: the rows enter Spark once and are collected once. Fill missing values runs on its own, and
the steps before the last of each run show no row counts.

## Docker image of the spark environment

```bash
docker build --build-arg PLUGINS=spark --build-context plugins=plugins -t modelwright-spark-worker backend
```

Run this from the repository root. The image adds a Java runtime and this plugin, with PySpark, to the backend image.

## Where Spark runs

Spark runs in local mode inside the process that runs the step. To use a cluster, set `SPARK_MASTER_URL` (for example
`spark://host:7077`) and `SPARK_CONF` on the Settings page.

## Limits

- Data pipelines: rows pass through the backend between steps, unless a build runs them as one plan (above). Within a
  plan, a step that reads its frame (fill values, a type's lost values) runs the plan up to it again. Spark spreads each step's work over cores or machines, not the
  pipeline's data.
- A data-pipeline preview starts Spark in the preview process, which takes a few seconds.
- Data-pipeline results match the built-in engine. One exception: text counts as a number only in decimal or
  scientific notation. See ISS-0554 in `docs/design/ISSUES.md`.
- Text steps: a text similar to an earlier one is dropped even when that earlier one was dropped too, so a chain of
  similar texts keeps only its first (the built-in step can keep a later one). An empty (null) text passes unchanged.
  See ISS-0557.
- Preprocessing: near duplicates and the held-out pick can differ slightly from the single-process engine. See D23
  §10.1.
