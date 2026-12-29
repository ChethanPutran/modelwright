# modelwright-timeseries

A Modelwright plugin for **time series**: values measured over time, such as a power station's load by the hour.

- **Featurize step:** the data type Time series cuts a series into windows. Each row holds the last values of every
  numeric column and the value, or the next several values, to predict.
- **Model Studio:** the template TCN forecaster, sized for your windows.
- **Templates and samples:** the pipeline template "Time-series forecaster", which the "Time series" start of a new
  project uses, and the sample "Power demand".

These were part of the platform before this plugin and keep their ids, so saved graphs and pipelines work as before once
it is installed. Forecasters that were already trained run and are evaluated (sMAPE, MASE) without it.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-timeseries   # with the other extras you use
```

In Docker: `PLUGINS="timeseries"` (Compose installs it by default, with `onnx`, `graph` and `3d`).
