# modelwright-polars

A Modelwright plugin that adds **Polars** as a framework for data pipelines. A default Modelwright install offers the
built-in engine and pandas only.

## Install

On the Plugins screen, under "Available to install", or by hand:

Install the plugin into the backend's environment:

```bash
cd backend
uv sync --extra cpu --extra plugin-polars      # pulls in Polars
```

The backend's `plugin-polars` extra installs the plugin from this folder (editable). Keep the extra in every later
`uv sync`, with your other extras; a sync without it removes the plugin. In Docker, name it in the image's `PLUGINS`
build argument (see `docs/DEPLOYMENT.md`).

Restart the backend. The plugin has no permissions to approve, so it loads at start-up and shows on the **Plugins**
page. Disabling it there removes the framework.

## Use

In a data pipeline, choose **Framework: Polars**. These table steps run on Polars: filter rows, select columns,
remove duplicate rows, drop and fill missing values, rename columns, sort rows and convert a column's type. Sources,
image steps, split and output run on the built-in engine.
The editor's **Code** view shows these steps as Polars code.

## Limits

Results match the built-in engine, values keep their types, and the step warnings are shown. One exception: text
counts as a number only in decimal or scientific notation, so `1_000` stays text. See ISS-0554 in
`docs/design/ISSUES.md`.
