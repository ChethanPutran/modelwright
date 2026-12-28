# modelwright-3d

A Modelwright plugin for **point clouds**: 3D shapes given as lists of x, y, z points, as from a scanner.

- **Featurize step:** the data type Point cloud describes each cloud by its extents, spread and distances to the centre,
  one table row per cloud, which any table model can train on. A folder holds one sub-folder of clouds per class, as
  `.npy`, `.xyz`, `.txt`, `.csv` or `.pts` files.
- **Model Studio:** the components Shared MLP (per point), Max-pool over points, Farthest-point sampling and kNN grouping,
  for networks that read the points themselves.

These were part of the platform before this plugin and keep their ids, so saved graphs and pipelines work as before once
it is installed. Models that were already trained run without it.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-3d   # with the other extras you use
```

In Docker: `PLUGINS="3d"` (Compose installs it by default, with `onnx` and `graph`).
