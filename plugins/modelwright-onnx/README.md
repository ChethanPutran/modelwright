# modelwright-onnx

A Modelwright plugin that exports Model Studio models to **ONNX**, so other programs can run them.

- **Optimization step:** the type "ONNX export" writes `model.onnx` with any batch size. It is checked against the
  PyTorch model on a batch the export did not see, and not saved when the answers differ.
- **Export on the Models screen:** the ONNX format.
- **ONNX Runtime:** exported models can be evaluated, tried and deployed in Modelwright (on the CPU).

It exports graph models with one number input. Language models, and graphs with several inputs, are refused with the
reason. A scikit-learn model also needs the package `skl2onnx`, which this plugin does not install.

These features were part of the platform until 0.1.0 of this plugin and keep their ids, so saved pipelines and exported
models work as before once it is installed.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-onnx   # with the other extras you use
```

In Docker: `PLUGINS="onnx"` (Compose installs it by default).
