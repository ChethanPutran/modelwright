# modelwright-spark

A Modelwright plugin that adds **Apache Spark** as a framework for data pipelines. A default Modelwright install does
not include PySpark. Without this plugin, the data-pipeline editor offers the built-in engine, pandas and Polars.

## Install

Install the plugin into the backend's environment. It needs Java 17 or later on the machine.

```bash
cd backend
uv pip install ../plugins/modelwright-spark      # pulls in PySpark
```

`uv sync` removes packages that are not in `uv.lock`. Run `uv sync --inexact` to keep the plugin, or install it again
after a sync.

Restart the backend. The plugin has no permissions to approve, so it loads at start-up and shows on the **Plugins**
page. Disabling it there removes the framework. If Java is missing, the plugin shows as failed, with the reason.

## Use

In a data pipeline, choose **Framework: Apache Spark**. These table steps run on Spark: filter rows, select columns,
remove duplicate rows, drop and fill missing values, rename columns, sort rows and convert a column's type. Sources,
image steps, split and output run on the built-in engine.

Spark runs in local mode inside the backend process. To use a cluster, set `SPARK_MASTER_URL` (for example
`spark://host:7077`) and `SPARK_CONF` on the Settings page.

## Limits

- Rows pass through the backend between steps. Spark spreads each step's work over cores or machines, not the
  pipeline's data.
- A preview starts Spark in the preview process, which takes a few seconds.
- Results match the built-in engine. One exception: text counts as a number only in decimal or scientific notation.
  See ISS-0554 in `docs/design/ISSUES.md`.
