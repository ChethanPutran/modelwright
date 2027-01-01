# Model Studio

Model Studio is a canvas for drawing neural networks. While you draw, the server works out every tensor's shape and points
at mistakes; when you are done, it writes readable PyTorch and trains that.

## In short

- **The graph is the source.** It is stored as a document, and the code, the checks and the training all come from it.
- **Mistakes show before training.** Shapes, types, parameters and the size of the model are checked as you edit.
- **The code is yours.** You can read it, edit it back into the graph, or export it as a project that runs without
  Modelwright.
- **Several people can edit one graph at once.**
- **Classical models fit in too.** Random forests and other scikit-learn estimators are drawn on the same canvas.

```mermaid
flowchart LR
  C["Canvas<br/>nodes and edges"] --> G[("Model graph<br/>revisions")]
  T["Templates"] --> G
  I["Import<br/>torchvision, timm,<br/>Hugging Face"] --> G
  G --> V["Validate<br/>shapes, types, size"]
  V -->|"problems and fixes"| C
  V --> K["Generate<br/>PyTorch code"]
  K --> D["Dry run<br/>one forward pass"]
  K --> TR["Train"]
  K --> X["Export<br/>a standalone project"]
  K -->|"edited code"| C
```

## What you draw with

An install without plugins has 94 components; with all plugins there are 115.

| Group | Examples |
|---|---|
| Layers | Linear, convolution, pooling, normalisation, activation, dropout |
| Sequence and attention | Embedding, LSTM, multi-head attention, transformer blocks, mixture of experts, state-space (Mamba) |
| Maths and shape | Add, multiply, reshape, concatenate |
| Losses and metrics | For graphs that define their own training objective |
| Classical ML | 20 scikit-learn estimators, scalers and PCA |
| Library and external | A whole Hugging Face, timm or torchvision module as one node |
| Your own | Custom components you write as PyTorch code |

Each component states its parameters, its ports, how it changes shapes, how many weights it has and the code it becomes. The
palette, the side panel, the checks and the code all read that one definition.

There are 19 starter graphs without plugins and 54 with all of them. They range from a small table classifier to ResNet, a
vision transformer, GPT, Llama and Mamba models, and a sequence-to-sequence transformer.

## From graph to trained model

1. **Save.** Every saved change of the graph makes a revision, named by a hash of its content. Moving nodes around does not.
   Two revisions can be compared.
2. **Validate.** The checks run in order and keep going after an error, so one bad node does not hide others. Many
   problems come with a fix you can apply.
3. **Generate.** The same graph always gives the same code. Each node becomes one line you can find again by its name.
4. **Dry run.** The code runs once on made-up input to confirm the shapes.
5. **Train.** The Model Graph step hands one exact revision to the Training step, so a later edit does not change a run.

A trained graph is a folder that explains itself:

| File | Holds |
|---|---|
| `graph.json` | The revision that was trained |
| `model.py` | The generated code |
| `weights.safetensors` | The weights of the best validation epoch |
| `spec.json` | How to turn raw input into tensors, and outputs into labels |
| `metrics.json` | Metrics, seed and device |
| `input_reference.json` | What the training inputs looked like, used later to notice drift |

## Code in both directions

You can edit the generated code. The server reads it without running it and turns your edits into graph changes. A line
that matches no component becomes a custom-code node, so nothing is lost. If someone changed the graph in the meantime, you
are told instead of overwriting their work.

## Custom components

A custom component is a few lines of PyTorch with declared ports and a shape rule. The API process only parses it. **Run
Test** executes one forward pass, either in a limited child process or in a locked-down container with no network and a
read-only file system. With sign-in turned on, only the container is allowed.

## Editing together

Everyone who opens a graph joins its room. The server puts all changes in order and sends them to everybody. When two
people change the same field, the later change wins and both are told. The result is saved as a revision after a quiet
moment.

## Looking inside

- **Tensor inspector:** runs a sample through the graph and shows values per node, and attention maps.
- **Runs:** lists the runs that trained this graph.
- **Comments:** can be attached to a node.

## Where the code is

| Part | Code |
|---|---|
| The stored document | `core/engines/model_studio/mgir.py`, `store.py` |
| Components and templates | `components.py`, `component_packs*.py`, `estimators.py`, `templates*.py` |
| Checks | `validator.py`, `shapes.py`, `dryrun.py` |
| Code | `codegen.py`, `code_sync.py`, `export.py` |
| Training | `trainer.py`, `estimator_trainer.py` |
| Shared editing | `live.py` |
| The canvas | `frontend/src/pages/ModelStudio/` |
| Design | [D09](../design/d09-graph-ir.md), [D10](../design/d10-visual-editor.md), [D12](../design/d12-codegen-and-sync.md) |

## Limits

- A graph with custom code can be trained only while sign-in is off, because the training process has no sandbox
  (ISS-0206).
- Estimator graphs work on numeric table columns only, as one chain, and cannot be mixed with network layers (ISS-0398).
  They have no project export and no code editing (ISS-0395).
