# modelwright-graph

A Modelwright plugin for **graph data**: things (nodes) and the links between them (edges), such as power grids,
molecules or social networks.

- **Featurize step:** the data type Graph describes each graph by its size, degrees and triangles, one table row per
  graph. A folder holds one sub-folder of graph files (`.json`, or an edge list) per class.
- **Model Studio:** the components Graph attention, Graph isomorphism (GIN), Graph Transformer layer and Graph readout,
  and two graph templates that use them. (Graph convolution is part of the platform.)
- **Templates and samples:** the pipeline template "Graph classifier", the sample "Rings, trees and communities" and the
  guided project "Lights out".

These were part of the platform before this plugin and keep their ids, so saved graphs and pipelines work as before once
it is installed. Models that were already trained run without it.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-graph   # with the other extras you use
```

In Docker: `PLUGINS="graph"` (Compose installs it by default, with `onnx`).
