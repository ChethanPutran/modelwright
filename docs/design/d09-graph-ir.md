# D09: Computational graph IR (MGIR) and tensor/graph validation

Purpose: define the platform-owned model graph intermediate representation (MGIR), the component library contract, and the validator that checks graphs before anything runs (spec deliverable 9 and module C).

Status: draft. Slice 1 implemented 2026-12-18 in `backend/src/backend/core/engines/model_studio/` (`mgir.py`, `components.py`, `shapes.py`, `validator.py`, `dryrun.py`). Implemented: one top-level definition per submodel, component nodes, `=expressions` over definition params, passes P1–P3 and P6, the meta-device dry-run (P7, in process because only platform templates run), the d09 error codes with fixes. Slice 2 (2026-12-18, `feat/model-studio-subgraphs`): definitions as node ops. A node whose `op` names another definition is checked by analysing that definition with the instance's arguments and the actual incoming types (a declared input type then only fixes rank and dtype family); errors inside surface on the instance as `E-SUBGRAPH-001`, recursion as `E-STRUCT-010`. `analyze(package, definition=...)` (and `POST /model-studio/validate` with `definition`) checks one definition on its own with its declared input types and parameter defaults. Loss components (`core.loss.*`: cross-entropy, MSE, L1, Huber, BCE-with-logits) and an `objective` submodel (inputs: prediction, target; output: scalar loss) that the graph trainer uses as its loss. Not yet: `enabled_if`/`shares`/ties, `Repeat`/`Scan`, union-find fast path, P4/P5, incremental validation, `/model-graphs/{id}/ops`. The catalog endpoint adds `x-kind` and `x-suggested` (starting value for required params) to each property.

Related: [d10-visual-editor.md](d10-visual-editor.md) (how MGIR is edited), [d12-codegen-and-sync.md](d12-codegen-and-sync.md) (how MGIR becomes PyTorch and back), [d13-training-execution.md](d13-training-execution.md) (how sub-models are trained), [d11-data-pipeline-architecture.md](d11-data-pipeline-architecture.md) (dataset schemas use the same shape notation), [d17-security-and-isolation.md](d17-security-and-isolation.md) (sandbox for custom code), [d18-api-and-plugins.md](d18-api-and-plugins.md) (plugin packaging).

---

## 1. Starting point

Nothing in the repository represents a neural network as a graph today (see [01-audit.md](01-audit.md), modules B and C at 0%). What exists and is reused:

| Existing piece | Where | How MGIR reuses it |
|---|---|---|
| Backend-served stage schemas (`fields`, `options`, `default`, `disabled` for "coming soon") | `core/pipeline/engine/stage_catalog.py`, `GET /api/v1/pipelines/stages` | Same pattern for the component catalog: the backend is the only source of what can be placed on the canvas, and the frontend renders forms from served schemas. |
| DAG validation (cycle detection, dependency errors) | `core/pipeline/engine/dag_validator.py` | The structural pass reuses the Kahn-style approach; the model validator is a new module because it also checks types and shapes. |
| Artifact kinds and auto-wiring (`raw_data`, `clean_data`, `model`, ...) | `core/pipeline/engine/artifact_resolver.py` | A new artifact kind `model_graph` (a graph id plus revision) is what the training stage consumes. |
| Hard-coded GPT-2/BERT construction from `n_layer`, `n_head`, `n_embd` | `core/engines/ml/modalities/text/trainer.py::_build_model` | Becomes an MGIR template ("TinyGPT", section 5.2); the numbers move out of the training config into the graph. |

The new code lives in a proposed package `backend/src/backend/core/model_graph/` with sub-modules `ir` (pydantic models), `components` (registry and manifests), `shapes` (symbolic engine), `validate` (passes and diagnostics), `codegen` and `importers` ([d12](d12-codegen-and-sync.md)).

## 2. Requirements the IR must satisfy

1. Represent real architectures: branching, merging, residuals, multiple inputs and outputs, reusable blocks, repeated blocks, weight sharing and tying, stateful layers (BatchNorm buffers, RNN hidden state, KV cache).
2. Carry **symbolic** tensor types (named dims such as `B`, `T`, `C`, arithmetic on them, constraints) so the editor can show `[B, T, 512]` before any data exists, and support variable sequence lengths.
3. Hold module-level structure, not just primitive ops, so the editor shows "TransformerBlock ×12" and generated code reads like hand-written PyTorch.
4. Admit what cannot be expressed: custom-code nodes and imported opaque modules with declared signatures.
5. Be JSON, diffable, content-hashable and versioned, with UI layout kept apart from semantics.
6. Be backend-neutral in principle (PyTorch now; JAX/TF later by lowering), without pretending all ops exist everywhere.
7. Group several networks that are trained together (GAN, diffusion denoiser plus EMA copy, VAE encoder/decoder) as **named sub-models**, which is the contract [d13](d13-training-execution.md) relies on.

## 3. Decision: own IR vs existing IRs

| Option | Strengths | Weaknesses for this product |
|---|---|---|
| **ONNX** (protobuf `ModelProto`, versioned opsets) | Mature, portable, many runtimes, `dim_param` symbolic dims, local functions for reuse | Inference-oriented; layer structure is flattened to ops (a `Linear` becomes `Gemm`/`MatMul`+`Add`); symbolic dims are just strings, no constraints; no place for UI metadata other than doc strings; training semantics (dropout mode, BatchNorm stats update) awkward; no custom-Python story except custom domains that need a runtime kernel. |
| **torch.fx `Graph` / `GraphModule`** | Native to PyTorch, preserves module hierarchy (`call_module` nodes), easy to generate code from (`GraphModule.code`) | In-memory Python objects, not a stable serialisation format; node targets are live Python callables; no symbolic types unless you run `ShapeProp`/FakeTensor; no versioning guarantees; fails on data-dependent control flow. |
| **torch.export `ExportedProgram`** | Serialisable, sound tracing, dynamic shapes with `Dim` ranges and guards, Core ATen opset is defined and stable-ish | Requires an already-runnable module (cannot express a half-built graph in an editor); ATen-level (≈ hundreds of primitive ops), module hierarchy only as `nn_module_stack` metadata; generated code is unreadable for humans. |
| **MLIR / StableHLO** | The real cross-framework compiler IR (JAX, TF, torch-xla), formal semantics, versioned | Far too low level for a visual editor; heavy native toolchain; module/parameter concepts are lost; no human-friendly round trip to PyTorch source. |
| **Keras functional config** (`model.get_config()`) | Closest in spirit: layer-level JSON with inbound connections; Keras 3 runs on JAX, TF and PyTorch | Ties semantics to Keras layer classes; `None` dims only, no named symbolic dims or constraints; custom layers via registered Python classes; PyTorch would become a Keras backend rather than the primary target; generated code is Keras, not idiomatic PyTorch. |
| **Own IR (MGIR)** | Exactly the abstraction level the editor needs; UI metadata, symbolic shapes, sub-models, custom code and versioning designed in | We own the spec, migrations, shape rules and lowering for every component; risk of drift from PyTorch semantics. |

**Recommendation: own IR (MGIR), interoperating with the others rather than replacing them.**

- MGIR is the **authoring** format: component-level, symbolic, editable, JSON.
- **Lowering** goes through generated PyTorch source ([d12](d12-codegen-and-sync.md)). Exports to ONNX and `torch.export` are produced *from the generated module*, never written directly from MGIR. That avoids writing and maintaining our own ONNX converter.
- **Import** uses torch.fx (module-level, hierarchy preserved) first and `torch.export` as a fallback ([d12](d12-codegen-and-sync.md) §8).
- Primitive math ops in MGIR use names and semantics of the PyTorch function they lower to (`add`, `matmul`, `cat`, `softmax(dim)`), so lowering and import are mechanical and the semantics question is "whatever PyTorch does".
- MLIR/StableHLO and Keras are **later lowering targets** for optional JAX/TF backends, reached from MGIR via per-component lowering templates (section 9), not adopted as the core.

The drift risk is mitigated by the dry-run (section 13): every component's shape rule is continuously tested against real PyTorch on meta tensors.

## 4. Core concepts

```mermaid
classDiagram
  class ModelPackage {
    mgir_version
    id, name
    imports: component libs + versions
    symbols: SymbolDecl[]
    definitions: map~name, Definition~
    submodels: map~name, SubmodelRef~
    layout (non-semantic)
  }
  class Definition {
    params: ParamDecl[]
    inputs: PortDecl[]
    outputs: PortDecl[]
    nodes: Node[]
    edges: Edge[]
    methods: map~name, MethodGraph~
    ties: Tie[]
  }
  class Node {
    id (python identifier)
    uid (immutable)
    op: component@version | definition name
    params: values or expressions
    enabled_if?
    shares?
    placement?
  }
  class Edge { src "node:port" ; dst "node:port" }
  ModelPackage --> Definition
  Definition --> Node
  Definition --> Edge
  Node --> Definition : instance of
```

- **ModelPackage**: the stored document. One package may define several **submodels** (named entry points that the training program builds by name: `model`, or `generator` and `discriminator`, or `denoiser`).
- **Definition**: a reusable subgraph with typed parameters, input ports and output ports. It lowers to one `nn.Module` class. The top-level graph of a submodel is itself a definition.
- **Node**: an *instance* of either a library component (`core.nn.Conv2d@1`) or a definition (`BasicBlock`). Each node is also a member module (one set of parameters) unless `shares` says otherwise.
- **Edge**: tensor flow from one output port to one input port. An input port has at most one incoming edge; an output port may fan out.
- **Port**: a named, typed slot. Port types are declared on definitions, custom nodes and graph inputs; everywhere else they are **inferred** and never stored.

### 4.1 Value types

```text
ValueType :=
    Tensor{ dtype: DType | DTypeClass, shape: Shape, device?: DeviceConstraint, layout?: "strided"|"sparse_coo"|"jagged" }
  | Scalar{ kind: "int"|"float"|"bool" }            // e.g. a timestep t for diffusion conditioning
  | Tuple[ValueType, ...]                            // e.g. LSTM (h, c)
  | Optional[ValueType]                              // e.g. an optional attention mask
  | Graph{ x: Tensor, edge_index: Tensor, ... }      // named struct, for GNN batches (PyG-style)
DType      := float32 | float16 | bfloat16 | float64 | int64 | int32 | int8 | uint8 | bool | complex64
DTypeClass := floating | integral | any             // used in component signatures
Shape      := [Dim, ...] | [ "...", Dim, ... ]      // "..." = any number of leading dims
Dim        := int | SymbolName | Expr | "?"         // "?" = unknown, not checked
```

Named structs (`Graph{...}`) exist because GNN and point-cloud models pass several tensors with linked dims (`x: [N, F]`, `edge_index: [2, E]`, `batch: [N]`). Treating them as one value keeps edges readable on the canvas.

### 4.2 Symbols and constraints

Each package declares the symbols its graphs use. A symbol has a kind and optional range; constraints relate symbols.

```json
"symbols": {
  "B": {"kind": "batch", "min": 1, "example": 8},
  "T": {"kind": "seq", "min": 1, "max": "max_len", "example": 128},
  "H": {"kind": "spatial", "min": 1, "example": 32},
  "W": {"kind": "spatial", "min": 1, "example": 32}
}
```

- `example` values are used for concrete display (`8×128×256`), counterexamples in error messages and memory estimates. The training recipe or dataset schema ([d11](d11-data-pipeline-architecture.md)) can override them with real values.
- `max` can reference a definition parameter (`max_len`), giving a checked constraint `T <= max_len`.
- Dims inside a definition may use the definition's integer parameters (`C`, `d_model`) and arithmetic: `"3*d_model"`, `"floor((H - 1)/2) + 1"`, `"C // n_heads"`.

### 4.3 dtype, device and placement

- dtypes are inferred with PyTorch promotion rules (`torch.promote_types` semantics), from the declared graph-input dtypes and each component's dtype rule (`Embedding` requires integral indices and outputs the parameter dtype; comparison ops output `bool`).
- **Autocast is not in the graph.** The precision policy lives in the training recipe ([d13](d13-training-execution.md) §2: `param_dtype`, `compute_dtype`). The validator evaluates dtype rules under that policy when a recipe is attached, which is how it catches "`bfloat16` on a GPU without bf16 support" or "fp16 into a custom op declared float32-only".
- **Device is not in the graph either**, except as *constraints*: a node may declare `placement: {"requires": "cuda"}` (a custom CUDA kernel, FlashAttention-only path) or a placement group hint (`"group": "stage1"`) used later for pipeline parallelism. Actual devices come from the run spec.

### 4.4 Static control flow, recurrence and state

What MGIR expresses statically:

| Construct | MGIR form | Lowers to |
|---|---|---|
| Optional node decided by params | `enabled_if: "stride != 1 or in_ch != out_ch"`. A disabled node with one input and one output of the same type becomes a pass-through (identity). | `nn.Identity()` or an `if` in `__init__` |
| Repeat a block N times (static N) | `core.Repeat{n, body: "TransformerBlock", args}` node; body has one input and one output of the same type | `nn.ModuleList` plus a `for` loop |
| Recurrent cells | `core.nn.LSTM`, `GRU`, `RNN` as single nodes; hidden state is an explicit optional input and output port (`Tuple[h, c]`) | `nn.LSTM(..., batch_first=True)` |
| Scan-style recurrence (SSM, custom RNN cell over time) | `core.Scan{body, dim}`: body maps `(state, x_t) -> (state, y_t)`; statically shaped state | Python `for` over `x.unbind(dim)` (or a library selective-scan component) |
| Buffers (BatchNorm running stats, rotary tables) | Declared by the component manifest as `buffers`, not as ports | `register_buffer` |
| Train/eval differences (dropout, BatchNorm) | Implicit module mode, as in PyTorch | `self.training` |
| Weight sharing | `shares: "<node id>"` (same component, same params) | Re-use the same member module |
| Weight tying across components | `ties: [{"dst": "head.weight", "src": "tok_emb.weight"}]` with a shape check | `self.head.weight = self.tok_emb.weight` |

> As implemented (B2, ISS-0585): `shares: "<node id>"` ties the node's `weight` to that node's `weight`, which is the
> tying row above written on the node (there is no separate `ties` field). A component offers a weight through
> `Component.weight_shape` (`Linear` `[out, in]`, `Embedding` `[num, dim]`), the shapes must be equal and ties do not
> chain (E-STRUCT-011). Other parameters, such as the Linear's bias, stay the node's own. The shared tensor is counted
> once, on the source. Generated code calls `mgir_tie_weights(self, {"head.weight": "embed.weight"})`, which ties the
> tensors and adds state-dict hooks: the tied name is left out of `state_dict()` and filled back on load, so weight
> files (safetensors refuses shared tensors) hold one copy and every save and load site works unchanged. Reusing a
> whole member module stays unimplemented. `enabled_if` is still refused (E-STRUCT-008).
| KV cache / incremental decoding state | Explicit `Optional` state ports on attention components; caching policy is a lowering option | Component-specific code |

What MGIR **does not** express, by design: data-dependent branching (`if x.sum() > 0`), loops with data-dependent trip counts, early exit, dynamic routing that changes graph structure (mixture-of-experts token dispatch is offered as a library component whose internals are code, not as graph control flow), Python side effects. These must be **custom-code nodes** (section 8). This is the same boundary `torch.export` draws (it needs `torch.cond` for data-dependent branches), so importers and the IR agree on what is "graph".

## 5. JSON format and full examples

### 5.1 ResNet basic block with residual add

A package with one definition (`BasicBlock`, parameterised) and a submodel that stacks two instances.

```json
{
  "mgir_version": "0.1.0",
  "kind": "model_package",
  "id": "mg_01JF6Q8Y2Z",
  "name": "resnet_stage",
  "imports": {"core": "mgir-core@0.1.0"},
  "symbols": {
    "B": {"kind": "batch", "min": 1, "example": 8},
    "H": {"kind": "spatial", "min": 1, "example": 32},
    "W": {"kind": "spatial", "min": 1, "example": 32}
  },
  "definitions": {
    "BasicBlock": {
      "doc": "ResNet basic block (He et al. 2016), post-activation.",
      "params": [
        {"name": "in_ch", "type": "int", "min": 1},
        {"name": "out_ch", "type": "int", "min": 1},
        {"name": "stride", "type": "int", "default": 1, "enum": [1, 2]}
      ],
      "inputs":  [{"name": "x", "type": {"dtype": "floating", "shape": ["B", "in_ch", "H", "W"]}}],
      "outputs": [{"name": "y"}],
      "nodes": [
        {"id": "conv1", "uid": "n1", "op": "core.nn.Conv2d@1",
         "params": {"in_channels": "=in_ch", "out_channels": "=out_ch", "kernel_size": 3,
                    "stride": "=stride", "padding": 1, "bias": false}},
        {"id": "bn1",   "uid": "n2", "op": "core.nn.BatchNorm2d@1", "params": {"num_features": "=out_ch"}},
        {"id": "relu1", "uid": "n3", "op": "core.act.ReLU@1"},
        {"id": "conv2", "uid": "n4", "op": "core.nn.Conv2d@1",
         "params": {"in_channels": "=out_ch", "out_channels": "=out_ch", "kernel_size": 3,
                    "stride": 1, "padding": 1, "bias": false}},
        {"id": "bn2",   "uid": "n5", "op": "core.nn.BatchNorm2d@1", "params": {"num_features": "=out_ch"}},
        {"id": "proj",  "uid": "n6", "op": "core.nn.Conv2d@1",
         "enabled_if": "stride != 1 or in_ch != out_ch",
         "params": {"in_channels": "=in_ch", "out_channels": "=out_ch", "kernel_size": 1,
                    "stride": "=stride", "padding": 0, "bias": false}},
        {"id": "proj_bn", "uid": "n7", "op": "core.nn.BatchNorm2d@1",
         "enabled_if": "stride != 1 or in_ch != out_ch", "params": {"num_features": "=out_ch"}},
        {"id": "add",   "uid": "n8", "op": "core.math.add@1"},
        {"id": "relu2", "uid": "n9", "op": "core.act.ReLU@1"}
      ],
      "edges": [
        {"src": "$in:x",      "dst": "conv1:x"},
        {"src": "conv1:out",  "dst": "bn1:x"},
        {"src": "bn1:out",    "dst": "relu1:x"},
        {"src": "relu1:out",  "dst": "conv2:x"},
        {"src": "conv2:out",  "dst": "bn2:x"},
        {"src": "$in:x",      "dst": "proj:x"},
        {"src": "proj:out",   "dst": "proj_bn:x"},
        {"src": "bn2:out",    "dst": "add:a"},
        {"src": "proj_bn:out","dst": "add:b"},
        {"src": "add:out",    "dst": "relu2:x"},
        {"src": "relu2:out",  "dst": "$out:y"}
      ]
    },
    "Stage": {
      "params": [{"name": "in_ch", "type": "int"}, {"name": "out_ch", "type": "int"}],
      "inputs":  [{"name": "x", "type": {"dtype": "float32", "shape": ["B", "in_ch", "H", "W"]}}],
      "outputs": [{"name": "y"}],
      "nodes": [
        {"id": "block1", "uid": "s1", "op": "BasicBlock", "params": {"in_ch": "=in_ch", "out_ch": "=out_ch", "stride": 2}},
        {"id": "block2", "uid": "s2", "op": "BasicBlock", "params": {"in_ch": "=out_ch", "out_ch": "=out_ch", "stride": 1}}
      ],
      "edges": [
        {"src": "$in:x", "dst": "block1:x"},
        {"src": "block1:y", "dst": "block2:x"},
        {"src": "block2:y", "dst": "$out:y"}
      ]
    }
  },
  "submodels": {"model": {"definition": "Stage", "args": {"in_ch": 64, "out_ch": 128}}},
  "layout": {"BasicBlock": {"conv1": [0, 0], "bn1": [0, 90], "proj": [260, 90]}}
}
```

Conventions shown here:

- Parameter values are literals or **expressions** prefixed with `=` evaluated against the enclosing definition's params (`"=out_ch"`, `"=2*d_model"`). Expressions use a small, safe grammar (arithmetic, comparisons, `and/or/not`, `min/max/floor/ceil`), parsed with a dedicated parser, never `eval`.
- Port references are `node:port`; `$in:` and `$out:` refer to the definition's own ports.
- Output port types are inferred. For `BasicBlock` with `stride=2` the validator derives `y: float32 [B, out_ch, floor((H-1)/2)+1, floor((W-1)/2)+1]` and shows `8×128×16×16` with example bindings.
- Nodes may carry a display `label` ("Classifier head") and a short `note` shown in place of the parameter summary; graph ports may carry a `label` ("Image input") and a `note`. They are display text only.
- **Provenance.** `x-paper` on the package (`{source, doc_id, title, arxiv_id, doi, role: "baseline" | "variant", idea}`) names the paper a graph was built from; `x-source` on a node (`{page, quote, stated}`) gives the place that describes it, with `stated: false` when the paper does not say it. Doc Explainer writes both. They are kept through save, revisions, code sync and bundles, and do not count as a change: a graph saved again with only its provenance edited updates the working copy and keeps its revision, as with labels.
- `layout` is outside the semantic content. `layout["$view"][<definition>] = {"nodes": "card"}` draws that definition's nodes as cards (a title row and a caption, left-to-right edges) instead of single-line nodes. The **content hash** (sha256 of canonical JSON with sorted keys, `layout`, `doc`, the display `label`/`note` and the provenance `x-paper`/`x-source` removed) identifies a revision for caching, reproducibility records ([d16](d16-storage-and-experiments.md)) and codegen.

### 5.2 Transformer block and TinyGPT (repeat, tying, integer inputs)

```json
{
  "mgir_version": "0.1.0",
  "kind": "model_package",
  "id": "mg_01JF6RA1MC",
  "name": "tiny_gpt",
  "imports": {"core": "mgir-core@0.1.0"},
  "symbols": {
    "B": {"kind": "batch", "min": 1, "example": 32},
    "T": {"kind": "seq", "min": 1, "max": "max_len", "example": 256}
  },
  "definitions": {
    "TransformerBlock": {
      "doc": "Pre-LayerNorm decoder block with causal self-attention.",
      "params": [
        {"name": "d_model", "type": "int"}, {"name": "n_heads", "type": "int"},
        {"name": "d_ff", "type": "int"}, {"name": "dropout", "type": "float", "default": 0.0}
      ],
      "constraints": ["d_model % n_heads == 0"],
      "inputs":  [{"name": "x", "type": {"dtype": "floating", "shape": ["B", "T", "d_model"]}}],
      "outputs": [{"name": "y"}],
      "nodes": [
        {"id": "ln1",  "uid": "t1", "op": "core.norm.LayerNorm@1", "params": {"normalized_shape": "=d_model"}},
        {"id": "attn", "uid": "t2", "op": "core.attn.CausalSelfAttention@1",
         "params": {"d_model": "=d_model", "n_heads": "=n_heads", "dropout": "=dropout"}},
        {"id": "add1", "uid": "t3", "op": "core.math.add@1"},
        {"id": "ln2",  "uid": "t4", "op": "core.norm.LayerNorm@1", "params": {"normalized_shape": "=d_model"}},
        {"id": "ff1",  "uid": "t5", "op": "core.nn.Linear@1", "params": {"in_features": "=d_model", "out_features": "=d_ff"}},
        {"id": "act",  "uid": "t6", "op": "core.act.GELU@1"},
        {"id": "ff2",  "uid": "t7", "op": "core.nn.Linear@1", "params": {"in_features": "=d_ff", "out_features": "=d_model"}},
        {"id": "drop", "uid": "t8", "op": "core.nn.Dropout@1", "params": {"p": "=dropout"}},
        {"id": "add2", "uid": "t9", "op": "core.math.add@1"}
      ],
      "edges": [
        {"src": "$in:x", "dst": "ln1:x"},   {"src": "ln1:out", "dst": "attn:x"},
        {"src": "$in:x", "dst": "add1:a"},  {"src": "attn:out", "dst": "add1:b"},
        {"src": "add1:out", "dst": "ln2:x"},{"src": "ln2:out", "dst": "ff1:x"},
        {"src": "ff1:out", "dst": "act:x"}, {"src": "act:out", "dst": "ff2:x"},
        {"src": "ff2:out", "dst": "drop:x"},
        {"src": "add1:out", "dst": "add2:a"}, {"src": "drop:out", "dst": "add2:b"},
        {"src": "add2:out", "dst": "$out:y"}
      ]
    },
    "TinyGPT": {
      "params": [
        {"name": "vocab_size", "type": "int", "default": 8192}, {"name": "max_len", "type": "int", "default": 256},
        {"name": "d_model", "type": "int", "default": 256},     {"name": "n_heads", "type": "int", "default": 4},
        {"name": "d_ff", "type": "int", "default": 1024},       {"name": "n_layers", "type": "int", "default": 4},
        {"name": "dropout", "type": "float", "default": 0.1}
      ],
      "inputs":  [{"name": "tokens", "type": {"dtype": "int64", "shape": ["B", "T"]}}],
      "outputs": [{"name": "logits"}],
      "nodes": [
        {"id": "tok_emb", "uid": "g1", "op": "core.emb.Embedding@1",
         "params": {"num_embeddings": "=vocab_size", "embedding_dim": "=d_model"}},
        {"id": "positions", "uid": "g2", "op": "core.math.arange_like@1", "params": {"dim": 1}},
        {"id": "pos_emb", "uid": "g3", "op": "core.emb.Embedding@1",
         "params": {"num_embeddings": "=max_len", "embedding_dim": "=d_model"}},
        {"id": "add", "uid": "g4", "op": "core.math.add@1"},
        {"id": "blocks", "uid": "g5", "op": "core.Repeat@1",
         "params": {"n": "=n_layers", "body": "TransformerBlock",
                    "args": {"d_model": "=d_model", "n_heads": "=n_heads", "d_ff": "=d_ff", "dropout": "=dropout"}}},
        {"id": "ln_f", "uid": "g6", "op": "core.norm.LayerNorm@1", "params": {"normalized_shape": "=d_model"}},
        {"id": "head", "uid": "g7", "op": "core.nn.Linear@1",
         "params": {"in_features": "=d_model", "out_features": "=vocab_size", "bias": false}}
      ],
      "edges": [
        {"src": "$in:tokens", "dst": "tok_emb:x"},
        {"src": "$in:tokens", "dst": "positions:x"},
        {"src": "positions:out", "dst": "pos_emb:x"},
        {"src": "tok_emb:out", "dst": "add:a"}, {"src": "pos_emb:out", "dst": "add:b"},
        {"src": "add:out", "dst": "blocks:x"},
        {"src": "blocks:y", "dst": "ln_f:x"}, {"src": "ln_f:out", "dst": "head:x"},
        {"src": "head:out", "dst": "$out:logits"}
      ],
      "ties": [{"dst": "head.weight", "src": "tok_emb.weight"}]
    }
  },
  "submodels": {"model": {"definition": "TinyGPT", "args": {}}}
}
```

Inferred types: `tok_emb:out [B, T, d_model]`, `positions:out int64 [T]`, `pos_emb:out [T, d_model]`, `add:out [B, T, d_model]` (broadcast), `logits float32 [B, T, vocab_size]`. The constraint `T <= max_len` (from the symbol declaration) is checked against dataset/recipe bindings; `d_model % n_heads == 0` is checked on the definition. The tie checks `head.weight` (`[vocab_size, d_model]`) against `tok_emb.weight` (`[vocab_size, d_model]`). This package is the template that replaces `n_layer/n_head/n_embd` in `core/engines/ml/modalities/text/trainer.py`.

### 5.3 Multi-network packages

```json
"submodels": {
  "generator":     {"definition": "DCGANGenerator",     "args": {"z_dim": 128}},
  "discriminator": {"definition": "DCGANDiscriminator", "args": {}}
}
```

- **GAN**: two submodels, no edges between them. How they interact (alternating updates, `G(z)` into `D`) is a training program concern ([d13](d13-training-execution.md)). The validator still checks the *interface contract* the GAN program declares: `generator.out` type must be assignable to `discriminator.x`.
- **Diffusion / flow matching**: one submodel `denoiser` (for example a UNet definition taking `x_t: [B, C, H, W]`, `t: [B]` and optional conditioning). Noise schedulers (DDPM, DDIM, flow-matching interpolants) are **training-recipe objects**, not graph nodes: they have no learned parameters and they drive the loop. Timestep embedding (sinusoidal plus MLP) *is* a graph component because it is part of the network.
- **VAE**: one submodel with `methods`: `forward(x) -> (recon, mu, logvar)`, plus `encode(x) -> (mu, logvar)` and `decode(z) -> recon`, whose nodes reference members of the forward graph through `shares`. The reparameterisation node is marked `stochastic: true` (it draws from the RNG), which matters for reproducibility checks.

### 5.4 pydantic model sketch

```python
from typing import Literal, Union
from pydantic import BaseModel, Field

ParamValue = Union[int, float, bool, str, list, dict, None]   # str starting with "=" is an expression

class TensorTypeSpec(BaseModel):
    dtype: str = "floating"                    # concrete dtype or class
    shape: list[Union[int, str]]               # int | symbol | expression | "?" | "..."
    layout: Literal["strided", "sparse_coo", "jagged"] = "strided"

class PortDecl(BaseModel):
    name: str
    type: TensorTypeSpec | dict | None = None  # None = inferred
    optional: bool = False

class Node(BaseModel):
    id: str = Field(pattern=r"^[a-z_][a-z0-9_]*$")    # becomes the Python attribute name
    uid: str                                         # immutable, survives renames
    op: str                                          # "core.nn.Conv2d@1" or a definition name
    params: dict[str, ParamValue] = {}
    enabled_if: str | None = None
    shares: str | None = None
    stochastic: bool = False
    placement: dict | None = None

class Edge(BaseModel):
    src: str                                         # "node:port" | "$in:port"
    dst: str                                         # "node:port" | "$out:port"

class Definition(BaseModel):
    doc: str = ""
    params: list[dict] = []
    constraints: list[str] = []
    inputs: list[PortDecl]
    outputs: list[PortDecl]
    nodes: list[Node]
    edges: list[Edge]
    ties: list[dict] = []
    methods: dict[str, "Definition"] = {}

class ModelPackage(BaseModel):
    mgir_version: str
    kind: Literal["model_package"] = "model_package"
    id: str
    name: str
    imports: dict[str, str]
    symbols: dict[str, dict] = {}
    definitions: dict[str, Definition]
    submodels: dict[str, dict]
    layout: dict = {}
```

The published JSON Schema (`/api/v1/model-studio/schema/mgir-0.1.json`) is generated from these models, so the frontend and plugin authors validate against the same thing.

## 6. Symbolic shapes

### 6.1 Notation and semantics

- A shape is a list of dims. A dim is an integer, a symbol (`B`), an expression over symbols and integer params (`floor((H-1)/2)+1`, `C // n_heads`), `"?"` (unknown) or the variadic marker `"..."` (leading dims, allowed once, only in component signatures and declared ports).
- Symbols are positive integers by default (`sympy.Symbol(name, integer=True, positive=True)`), which lets sympy simplify `floor` and modular expressions more often.
- **Variable sequence length** is a symbol, not a special case: `T` varies per batch, all ops are checked for every `T` that satisfies the constraints. Padded batches carry an `Optional` mask port; ragged tensors use `layout: "jagged"` (lowering to PyTorch nested tensors where supported, otherwise a custom component).

### 6.2 Broadcasting

PyTorch/NumPy rules: align from the right; each pair must be equal or one of them `1`. With symbols:

| Pair | Result | Diagnostic |
|---|---|---|
| `a == b` provable | `a` | none |
| one side is literal `1` | other side | none |
| both concrete, different, neither 1 | error `E-SHAPE-003` | with both shapes |
| symbolic, not provably equal | `a` (assume equal), record assumption `a == b` | warning `W-SHAPE-101` "assumed T == S"; promoted to error if the assumption is false for example bindings |
| one side `?` | other side | info: unchecked |

Assumptions are collected per graph revision and shown in the Problems panel; the dry-run (section 13) can confirm them with concrete values.

### 6.3 Shape inference algorithm

1. **Flatten for analysis, keep hierarchy for display.** Definitions are analysed once per distinct parameter binding (memoised by `(definition, args hash, input types hash)`), so 24 identical transformer blocks cost one inference.
2. **Topological order** over nodes (Kahn). A cycle is a structural error (recurrence must use `Scan`/RNN components).
3. **Per node**: collect input types from incoming edges; evaluate params (expressions against the definition's bound params); call the component's **shape rule**; it either returns output types or raises structured diagnostics.
4. **Shape rules bind patterns.** A rule's input pattern `["B", "Cin", "H", "W"]` binds local names to the incoming dims; a local name bound twice produces an equality constraint, checked by the solver.
5. **Solver**: equalities go into a union-find over symbols (fast path, covers most cases: `T == T`); anything involving arithmetic goes to sympy: `simplify(lhs - rhs)`; zero → proven; non-zero constant → error; otherwise try the example bindings plus a few random samples within ranges to find a counterexample (error with the concrete witness) or, failing that, record an assumption.
6. **Unknowns**: `"?"` becomes a fresh symbol `u17` so later equalities can still bind it (an unknown output of a custom node that then goes into `Linear(in_features=512)` is *refined* to 512 and shown as "inferred from downstream").
7. Outputs are simplified and stored in a per-revision cache, keyed by node uid; the editor reads both the symbolic form and the concrete form under example bindings.

```python
import sympy as sp

class ShapeEnv:
    def __init__(self, symbols: dict[str, dict]):
        self.sym = {n: sp.Symbol(n, integer=True, positive=True) for n in symbols}
        self.examples = {self.sym[n]: d.get("example") for n, d in symbols.items() if d.get("example")}
        self.assumptions: list[tuple[sp.Expr, sp.Expr, str]] = []

    def dim(self, d, params: dict[str, int]) -> sp.Expr:
        if isinstance(d, int):
            return sp.Integer(d)
        if d == "?":
            return sp.Symbol(f"u{len(self.sym)}", integer=True, positive=True)  # fresh unknown
        local = {**self.sym, **{k: sp.Integer(v) for k, v in params.items() if isinstance(v, int)}}
        return sp.sympify(d, locals={**local, "floor": sp.floor, "ceil": sp.ceiling})

    def require_equal(self, a: sp.Expr, b: sp.Expr, where: str) -> None:
        diff = sp.simplify(a - b)
        if diff == 0:
            return
        if not diff.free_symbols:
            raise ShapeMismatch(where, a, b, witness=None)
        if self.examples:
            av, bv = a.subs(self.examples), b.subs(self.examples)
            if av.is_number and bv.is_number and av != bv:
                raise ShapeMismatch(where, a, b, witness=(self.examples, av, bv))
        self.assumptions.append((a, b, where))     # cannot prove or refute: warn

def conv2d_rule(env: ShapeEnv, p: dict, x) -> dict:
    b, cin, h, w = x.shape                          # rule declares rank 4 (or 3 when unbatched)
    env.require_equal(cin, sp.Integer(p["in_channels"]), "Conv2d input channels")
    def out(size, k, s, pad, d):
        return sp.floor((size + 2 * pad - d * (k - 1) - 1) / s) + 1
    kh, kw = p["kernel_size"]; sh, sw = p["stride"]; ph, pw = p["padding"]; dh, dw = p["dilation"]
    return {"out": x.with_shape([b, sp.Integer(p["out_channels"]), out(h, kh, sh, ph, dh), out(w, kw, sw, pw, dw)])}
```

(Parameters are normalised to tuples by the component's param schema before the rule runs.) Integer-only reasoning with `floor` is where sympy is weakest; the counterexample search and the dry-run cover that gap.

**Alternatives for the solver**: hand-written unification only (fast, cannot handle `floor` arithmetic); sympy (good enough, pure Python, used by PyTorch's own symbolic shapes); an SMT solver such as z3 (complete for linear integer arithmetic with floor/mod, heavier dependency, harder error messages); reusing `torch.fx.experimental.symbolic_shapes.ShapeEnv` (exactly PyTorch's semantics but an internal API that changes between releases). **Recommendation**: union-find + sympy in the static validator; `ShapeEnv`/FakeTensor only inside the sandboxed dry-run where API churn is contained; z3 kept as an option if assumption warnings turn out to be noisy.

## 7. Multiple inputs and outputs

- Definitions declare ordered input and output ports; lowering maps them to positional `forward` arguments and a return value (single tensor, tuple, or a `NamedTuple` when there are more than two outputs; the choice is per-definition: `return_style: "tuple" | "namedtuple" | "dict"`).
- Optional inputs (`optional: true`) lower to `x: Optional[torch.Tensor] = None`. A node whose required input is unconnected is `E-STRUCT-004`; an unconnected optional input is fine.
- Components with variadic inputs (`cat`, `stack`, `sum`) declare a port group (`inputs: [{"name": "xs", "variadic": true}]`); edges target `cat:xs.0`, `cat:xs.1`, and the order is part of the semantics.
- Fan-out is free (one output to many consumers). Fan-in to a single input port is rejected (`E-STRUCT-005`, "use an `add`, `cat` or `stack` node").

## 8. Custom-code nodes and imported opaque modules

Two kinds of node hold code the platform cannot see into.

| | `custom` (user code) | `external` (imported module) |
|---|---|---|
| Source | Python in the package (`custom/<name>.py`), edited in Monaco | Importable class with pinned package version (`timm==1.0.x`, `transformers==4.x`) and constructor args |
| Typical origin | User writes it; unsupported region of edited code ([d12](d12-codegen-and-sync.md) §6) | fx/export import of an untraceable submodule; `pretrained_import` of a HF/timm/torchvision model |
| Signature | **Declared** ports with types (required) | Captured by the importer from a dry-run (shapes at example sizes) and editable |
| Shape knowledge | Optional shape function; else dry-run only | Dry-run only, unless the library ships a manifest |
| Weights | Owned by the node | May bind a pretrained weights artifact |

A custom node declaration:

```json
{
  "id": "gated_mix", "uid": "c1", "op": "custom",
  "code": {"module": "custom/gated_mix.py", "class": "GatedMix", "sha256": "9b1c..."},
  "params": {"dim": "=d_model"},
  "signature": {
    "inputs":  [{"name": "a", "type": {"dtype": "floating", "shape": ["...", "dim"]}},
                {"name": "b", "type": {"dtype": "floating", "shape": ["...", "dim"]}}],
    "outputs": [{"name": "out", "type": {"dtype": "floating", "shape": ["...", "dim"]}}]
  },
  "shape_fn": {"kind": "declarative"}
}
```

Shape-function options, in order of preference:

1. **Declarative** (default): the declared signature *is* the shape rule; `...` and named dims unify like any component.
2. **Expression** rule: per-output dim expressions over input dims and params (`"out": ["B", "2*dim"]`), evaluated by the same safe expression parser.
3. **Python `infer_shape(**input_shapes, **params)`**: arbitrary user Python, therefore executed **only in the sandbox** ([d17](d17-security-and-isolation.md)), asynchronously; results are cached per (code hash, input types). The editor shows "computing…" until it returns.
4. **None**: outputs are `?`, resolved by the dry-run.

The validator never executes user code in the API process. Declarative and expression rules are data and safe to evaluate there.

## 9. Component library specification

> As implemented (B2, ISS-0585): `component_packs_language.py` adds the language-model layers:
> `core.attn.CrossAttention` (`kdim`, optional bool `key_padding_mask`, True = padding),
> `core.attn.TransformerDecoderLayer` (`causal`, `norm_first`, `cross_attention` with an optional `memory`
> input), `core.nn.PositionalEmbedding` (learned, checks the
> sequence symbol's `max` against `max_len`), `core.nn.SinusoidalPositionalEncoding`, `core.nn.GatedMLP` (SwiGLU or
> GeGLU), `pack.ssm.MambaBlock` (the selective-scan mixer in plain PyTorch, a sequential scan) and
> `pack.moe.MixtureOfExperts` (top-k routing, capacity factor, second output `aux_loss`, the Switch load-balancing
> loss). `core.attn.MultiheadSelfAttention` gains `causal`, `num_kv_heads` (grouped-query) and `rope` / `rope_base`;
> with GQA or RoPE it lowers to the `MgirAttention` helper (`q_proj`, `k_proj`, `v_proj`, `out_proj`, scaled dot-product
> attention), otherwise to `MgirMultiheadAttention` (next note). A port may be `optional` (`PortSpec.optional`, shown in the
> catalog): it may stay unconnected, the shape rule does not see it and the lowering receives `None`. Symbols keep
> their declared `max` in `ShapeEnv.maxima` (`upper_bound`).

> As implemented (`feat/own-transformers`, 2026-12-27): no component lowers to torch's attention or Transformer classes.
> `component_packs_transformer.py` holds two helpers behind every `core.attn.*` component: `MgirMultiheadAttention`
> (self- or cross-attention, causal and padding masks) and `MgirTransformerLayer` (encoder or decoder layer, pre- or
> post-norm). They keep the parameter names, order and starting values of `nn.MultiheadAttention`,
> `nn.TransformerEncoderLayer` and `nn.TransformerDecoderLayer`, so earlier checkpoints, optimizer states and model
> imports load unchanged; `test_transformer_helpers.py` compares starting values, results and gradients with torch's.
> The tensor inspector sets `keep_weights` on the attention module to read its map.

> As implemented (`feat/starter-library`, 2026-12-27): `component_packs_modern.py` adds newer Transformer layers, written
> on PyTorch as helper classes: `pack.loop.LoopedTransformer` (one set of blocks applied several times),
> `pack.attn.LatentAttention` (multi-head latent attention: keys and values from a small shared latent),
> `pack.attn.DifferentialAttention` (the difference of two attention maps), `pack.diffusion.DiTBlock` (adaLN-Zero
> conditioning) and `pack.vision.Unpatchify` (patch tokens back to an image). Since 2026-12-29 the `pack.diffusion.*`, `pack.vae.*`,
> `pack.quant.*` and `pack.flow.*` components are in the `modelwright-generative` plugin, under the same ids.

> As implemented (`feat/component-packs`): besides `mgir-core` (`components.py`), `component_packs.py` registers
> layers that have no single `torch.nn` class: `pack.ssm.DiagonalSSM` (S4D-style diagonal state space, FFT
> convolution), `pack.diffusion.TimestepEmbedding` (sinusoidal plus MLP), `pack.vae.Reparameterize`,
> `pack.vae.GaussianKL`, `pack.gnn.GraphConv` (GCN on a dense adjacency) and the metrics `pack.metric.Accuracy` and
> `pack.metric.MeanAbsoluteError`. Each lowers to a helper module (`HELPERS`) that code generation copies into the
> generated file only when the graph uses it, so the file stays self-contained for the model server, the project
> export and the dry-run. Metrics as graph outputs: an objective graph may have more outputs after the loss; each must
> be a scalar and the graph trainer logs it as `val_<name>`. GAN training (`gan.py`, `feat/gan-recipe`): the training
> stage's task `gan` trains the graph as a generator (input `z: [B, Z]`) against a `discriminator` submodel (sample to
> one logit per row), alternating BCE steps with Adam(β1 = 0.5), on a table or an image folder, and logs D/G losses and
> a moment gap between generated and real data. The plugin entry-point group below is not implemented.

A component is described by a manifest. Core components ship in the platform (`mgir-core`); plugins ship more as Python packages registered in the `platform.plugins` entry-point group, whose items have manifest `kind: model_component` ([d18](d18-api-and-plugins.md) §6). For the MVP the backend serves the merged catalog at `GET /api/v1/model-studio/components`, mirroring `GET /pipelines/stages`. In the v2 API it becomes `GET /api/v2/components?kind=model_component`.

```yaml
id: core.nn.Conv2d
version: 1                       # bumps on breaking param/port changes; migrations below
category: cnn                    # palette grouping (d10)
label: Conv2d
summary: 2D convolution over [B, C, H, W]
docs_url: https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
params_schema:                   # JSON Schema (draft 2020-12)
  type: object
  required: [in_channels, out_channels, kernel_size]
  properties:
    in_channels:  {type: integer, minimum: 1, x-infer-from: "x.shape[-3]"}
    out_channels: {type: integer, minimum: 1}
    kernel_size:  {oneOf: [{type: integer, minimum: 1}, {type: array, items: {type: integer}, minItems: 2, maxItems: 2}]}
    stride:       {default: 1}
    padding:      {default: 0, oneOf: [{type: integer}, {type: array}, {enum: [same, valid]}]}
    dilation:     {default: 1}
    groups:       {type: integer, default: 1, minimum: 1}
    bias:         {type: boolean, default: true}
  x-rules:                       # cross-field checks with messages
    - expr: "in_channels % groups == 0 and out_channels % groups == 0"
      message: "in_channels and out_channels must both be divisible by groups"
    - expr: "not (padding == 'same' and max(stride) > 1)"
      message: "padding='same' is not supported for strided convolutions in PyTorch"
ports:
  inputs:  [{name: x, type: {dtype: floating, shape: ["...N", Cin, H, W]}}]
  outputs: [{name: out}]
shape_rule: {kind: python, ref: "mgir_core.shapes:conv2d_rule"}   # or kind: expression
dtype_rule: same_as_input
params_count: "out_channels * (in_channels // groups) * prod(kernel_size) + (out_channels if bias else 0)"
flops: "2 * numel(out) * (in_channels // groups) * prod(kernel_size)"
activation_saved: [x]            # tensors kept for backward, for the memory estimate
lowering:
  torch:
    member: "nn.Conv2d({in_channels}, {out_channels}, kernel_size={kernel_size}, stride={stride}, padding={padding}, dilation={dilation}, groups={groups}, bias={bias})"
    call: "{self}({x})"
    imports: ["from torch import nn"]
  onnx: {supported: true}
  jax: null                      # not available: validator error E-BACKEND-001 if targeted
ui: {color: "#2563eb", icon: grid_on, inline_params: [out_channels, kernel_size, stride]}
```

Notes:

- `x-infer-from` lets the editor fill `in_channels` automatically from the incoming edge (the most common source of shape errors in hand-written PyTorch), while the param stays explicit in the IR for reproducibility.
- Core shape rules are trusted platform code (Python). **Plugin** shape rules are either expression rules or Python running in the plugin's sandboxed worker unless the plugin is installed by an administrator as trusted ([d17](d17-security-and-isolation.md)).
- Components whose implementation is more than one PyTorch call (for example `CausalSelfAttention`, `TimestepEmbedding`, `UNetResBlock`, `SelectiveScan`) ship a **source template**: their class source is copied into the exported project's `components/` folder so exported code has no platform dependency ([d12](d12-codegen-and-sync.md)).
- Library coverage per spec category (MLP, CNN, RNN, attention, SSM, diffusion blocks, flow matching, GAN/VAE helpers, GNN via PyG-style message passing, point cloud, embeddings, norms, activations, losses, math) is a catalogue task listed in [d03-feature-breakdown.md](d03-feature-breakdown.md); losses are components but are placed in **objective graphs** referenced by the recipe, not in the architecture, to respect spec constraint 6.

### 9.x Classical estimators (`estimator.*`, ISS-0395 to ISS-0399)

Status note (2026-12-21, `core/engines/model_studio/estimators.py`). The `estimator` category adds 24 components over
scikit-learn: scalers and PCA (transforms), linear, ridge, lasso, elastic net, logistic regression, decision trees, random
forests, histogram gradient boosting, SVC and SVR, k-NN, Gaussian naive Bayes, k-means, and, with the plugin `plugins/modelwright-boosting`, xgboost and lightgbm
classifiers and regressors. Parameters, defaults and limits come from the Pydantic models in `estimator_config.py`.
Ports: input `x` (`float [B, F]`); a classifier outputs `pred` (`int64 [B]`) and `proba` (`[B, C]`), a regressor `pred`,
k-means `labels` and `transform` (`[B, k]`), a transform `out`. Parameter count is n/a (0) statically; the trainer reports the
fitted size. An estimator graph is one chain (transforms, then at most one model) and cannot contain neural-network
components (`E-EST-001`): estimators have no autograd, epochs or checkpoints, so code generation emits a scikit-learn
`Pipeline` (`build_model()`, `run(model, x)`) instead of PyTorch, the dry run fits the pipeline on random rows, and
`train_graph` hands the graph to `estimator_trainer.py`. The target is the dataset's target column, not a port. Models
are saved with skops (`model.skops`, SHA-256 in `spec.json`, loaded only after the hash and an allow-list of types
check; never pickle) and run by `ml/runtime/estimator_runtime.py`, which evaluation, batch inference and the
torch-free `/predict` server share.

## 10. Versioning and migration

Three independent version axes:

1. **IR schema** (`mgir_version`, semver). Minor versions add optional fields; major versions may restructure. The backend keeps an ordered list of migration functions `migrate_0_1_to_0_2(doc: dict) -> dict`; documents are migrated on read and re-saved as a new revision, never rewritten in place. Every migration has golden-file tests.
2. **Component versions** (`core.nn.Conv2d@1`). A component bump ships a migration of node params (`@1 → @2`, for example renaming `padding_mode` values). Old versions remain loadable until a deprecation window ends; the package `imports` block pins library versions like a lockfile.
3. **Package revisions**: each save is an immutable revision with a content hash; runs reference `(package id, revision, hash)`. Branching and diffs between revisions are graph diffs (added/removed/changed nodes by uid), which the editor shows ([d10](d10-visual-editor.md)).

Forward-compatibility rule: unknown fields under `x-*` keys are preserved verbatim, so plugins can annotate graphs without schema changes.

## 11. Validation design (module C)

### 11.1 Passes

```mermaid
flowchart LR
  A[P0 schema<br/>pydantic] --> B[P1 structure<br/>refs, ports, cycles, fan-in]
  B --> C[P2 params<br/>JSON Schema + x-rules]
  C --> D[P3 types & shapes<br/>symbolic inference]
  D --> E[P4 backend capability<br/>target: torch eager / compile / export / ONNX / JAX]
  E --> F[P5 device & precision<br/>run spec + recipe]
  F --> G[P6 resource estimate<br/>params, FLOPs, memory]
  G -.optional, async.-> H[P7 dry-run<br/>meta / FakeTensor in sandbox]
```

Each pass emits diagnostics `{code, severity, message, location: {definition, node_uid, port?, edge?}, fixes: [...]}`.

**As implemented (2026-12-18), P4 and P5** (`core/engines/model_studio/targets.py`). They run for the main model against a run target (`GraphTarget`: backend `torch` | `onnx` | `torch_int8`, device `auto` | `cpu` | `cuda`, precision `fp32` | `bf16` | `fp16`). The target is sent with `POST /model-studio/validate`; its JSON Schema is served in `GET /model-studio/components` and drives the "Run target" selects in the Problems panel.

- P4:
  - `E-BACKEND-001` for a component without a PyTorch lowering, and for `torch_int8` on a graph with no Linear layers (Linear, attention and transformer layers are quantized).
  - `W-BACKEND-101` for `onnx` when a graph input has symbolic dims after the batch, because the exporter keeps only the batch dynamic.
  - Every component exports with the dynamo exporter (measured 2026-12-18, including LSTM/GRU/RNN, attention and ConvTranspose2d), so there is no per-component ONNX list.
- P5:
  - `E-DEVICE-001`: CUDA asked for on a server without it.
  - `E-DEVICE-002`: fp16 on CPU, bf16 on a GPU without bf16, or int8 on CUDA.
  - `W-MEM-101`: the training estimate, scaled for precision, exceeds `memory_fraction` (0.9) of the device or host memory.

Compilation (`torch.compile` graph breaks) and JAX targets are not covered. Later passes run on what earlier passes could analyse (a param error on one node does not hide shape errors elsewhere; downstream of an unresolvable node types become `?`).

### 11.2 Error catalogue

| Code | Severity | Detects | Spec item |
|---|---|---|---|
| `E-STRUCT-001` | error | Cycle among nodes | invalid connections |
| `E-STRUCT-002` | error | Edge references a missing node/port | invalid connections |
| `E-STRUCT-003` | error | Output of a definition not produced | missing inputs |
| `E-STRUCT-004` | error | Required input port unconnected | missing inputs |
| `E-STRUCT-005` | error | Two edges into one input port | invalid connections |
| `W-STRUCT-101` | warning | Node whose outputs are unused (dead code) | |
| `E-PARAM-001` | error | Param fails JSON Schema (type, range, enum) | invalid configuration |
| `E-PARAM-002` | error | Cross-field rule fails (`d_model % n_heads`, groups) | invalid configuration |
| `E-SHAPE-001` | error | Rank mismatch | incompatible dims |
| `E-SHAPE-002` | error | Dim mismatch (provable or with witness) | incompatible dims |
| `E-SHAPE-003` | error | Not broadcastable | incompatible dims |
| `W-SHAPE-101` | warning | Equality assumed, not provable | dynamic dims |
| `E-TIE-001` | error | Tied parameters have different shapes | |
| `E-DTYPE-001` | error | dtype class mismatch (float into `Embedding` indices) | incorrect data types |
| `W-DTYPE-101` | warning | Silent promotion (float16 + float32 → float32 doubles memory) | incorrect data types |
| `E-BACKEND-001` | error | Component has no lowering for target backend | unsupported operations |
| `W-BACKEND-101` | warning | Supported but with graph breaks (`torch.compile`) or needs dynamic-shape export | unsupported operations |
| `E-DEVICE-001` | error | Node requires CUDA, run spec has CPU only | device compatibility |
| `E-DEVICE-002` | error | Precision policy unsupported by target hardware (bf16 on pre-Ampere GPU) | device compatibility |
| `W-MEM-101` | warning | Estimated peak memory > 90% of smallest device in run spec | memory problems |
| `E-MEM-001` | error | Parameters + optimizer state alone exceed device memory with chosen strategy | memory problems |
| `W-TRAIN-101` | warning | External node: it has no PyTorch code, so a run of the graph would stop at it | |
| `W-CUSTOM-101` | info | Custom node without shape function; shapes unchecked until dry-run | custom operations |
| `E-EST-001` | error | A neural-network component in an estimator graph (estimators and gradient-trained layers cannot share a graph) | estimator graphs |
| `E-EST-002` | error | Estimator graph is not one chain: more than one model, a model that is not last, a branch, or a `__` in a node id | estimator graphs |
| `E-EST-003` | error | Estimator graph output not from the last step, or not exactly one input | estimator graphs |
| `E-EST-004` | error | No longer raised: xgboost and lightgbm come with a plugin (D27), so a graph that uses them without it gets `E-STRUCT-007` naming the plugin | estimator graphs |
| `E-EST-005` | error | Classifier on a regression target (or the reverse), or several target columns; raised by the trainer | estimator graphs |
| `E-EST-006` | error | Estimators train on tables, not image folders; raised by the trainer | estimator graphs |
| `W-EST-101` | warning | Scale-sensitive estimator (SVM, k-NN, linear, k-means, PCA) with no scaler before it | estimator graphs |
| `W-EST-102` | warning | An objective graph is ignored by an estimator graph | estimator graphs |
| `E-DRYRUN-001` | error | Dry-run failed (traceback mapped to node) | ground truth |
| `W-DRYRUN-101` | warning | Dry-run shape disagrees with static rule (component bug) | ground truth |

### 11.3 Messages with fix suggestions

Messages name the user's nodes, show both sides with symbolic and concrete dims, explain the cause in one sentence, and offer machine-applicable fixes (the editor turns `fixes` into buttons that emit graph ops, [d10](d10-visual-editor.md)).

```text
E-SHAPE-002  TransformerBlock › ff1 (Linear)
  Input x has last dim 512, but ff1 expects in_features = 256.
    x:   [B, T, 512]   (8×128×512)   ← from attn.out
    ff1: in_features = 256
  Why: Linear acts on the last dimension; it must equal in_features.
  Fixes:
    [1] Set ff1.in_features = 512                    (recommended: matches upstream)
    [2] Insert Linear(512 → 256) before ff1
```

```text
E-SHAPE-002  BasicBlock › add (add)
  The two branches of the residual add have different spatial sizes.
    a (bn2):     [B, 128, floor((H-1)/2)+1, …]   → 16 when H = 32
    b (proj_bn): [B, 128, floor((H+1)/2)+1, …]   → 17 when H = 32
  Why: proj uses padding = 1 with kernel_size = 1, which grows the output by 1.
  Fixes:
    [1] Set proj.padding = 0
```

```text
E-DTYPE-001  TinyGPT › tok_emb (Embedding)
  Embedding needs integer token ids, but x is float32 (from $in:tokens).
  Fixes:
    [1] Change input "tokens" dtype to int64
    [2] Insert cast(int64) before tok_emb   (only if the values really are ids)
```

```text
W-MEM-101  submodel "model"
  Estimated peak training memory 21.4 GiB at B = 32, T = 2048 exceeds 90% of the
  smallest GPU in run spec "lab-2x3090" (24 GiB).
  Breakdown: params 1.3 GiB · grads 1.3 GiB · AdamW 2.6 GiB · activations 15.6 GiB · overhead 0.6 GiB
  Fixes:
    [1] Enable activation checkpointing on blocks (≈ −12 GiB)   (recipe)
    [2] Halve micro-batch and use gradient accumulation 2        (recipe)
    [3] Use bf16 compute                                        (recipe)
```

Fix suggestions come from three sources: per-code generic fixers (set the param to the observed dim, insert an adapter component such as `Linear`, `Conv1x1`, `cast`, `reshape`, `permute`), component-specific hints in the manifest (`x-fix` entries), and recipe-level fixes for memory and device issues (these edit the recipe, not the graph).

### 11.4 Memory and compute estimate

Per submodel, for a training recipe with optimizer `opt`, precision policy and micro-batch bindings:

```text
P      = Σ params_count(node)               (ties and shares counted once; trainable P_t ≤ P)
M_w    = P   · bytes(param_dtype)
M_g    = P_t · bytes(grad_dtype)
M_opt  = P_t · s_opt,  s_opt = 8 (Adam/AdamW, fp32 m and v), 4 (SGD momentum), 0 (SGD),
                       + 4 if param_dtype is 16-bit with fp32 master weights
M_act  = Σ_node Σ_{t ∈ activation_saved(node)} numel(t | bindings) · bytes(compute_dtype)
         (blocks with activation checkpointing contribute only their inputs)
M_peak ≈ M_w + M_g + M_opt + M_act + M_tmp + M_ctx
         M_tmp: largest single-op workspace (e.g. attention scores B·heads·T² without SDPA)
         M_ctx: CUDA context and allocator slack (≈ 0.5–1 GiB, measured per device type)
Sharding (FSDP/ZeRO-3, N ranks): (M_w + M_g + M_opt)/N + largest gathered unit
```

Worked number for TinyGPT (section 5.2) with defaults: `P = 2,097,152 (tok_emb) + 65,536 (pos_emb) + 4 × 789,760 (blocks) + 512 (ln_f) = 5,322,240` (head tied, counted 0). With fp32 AdamW: `16 bytes × P ≈ 85 MB` for weights, grads and optimizer state. Logits alone at `B=32, T=256, V=8192` in fp32 are `32·256·8192·4 B ≈ 268 MB`, which is why the estimate itemises per node: the user sees that the output head, not the blocks, dominates activation memory at this size.

The estimate is labelled "estimate" in the UI with its assumptions. The dry-run can replace `M_act` with a measured value (saved-tensor hooks on meta tensors), and real runs feed measured peaks back ([d16](d16-storage-and-experiments.md)) to calibrate `M_ctx` and `M_tmp` per device type.

### 11.5 Backend capability checks

Each target is a capability profile: `torch-eager` (everything with a torch lowering), `torch-compile` (flags components known to graph-break), `torch-export` (requires no custom node without `export_ok: true`; dynamic dims must map to `Dim` ranges), `onnx-opset-N`, and later `jax`. The validator runs P4 against the targets the user selected (default: torch-eager plus whatever deployment target the pipeline's deployment stage names).

### 11.6 Incremental validation for editor responsiveness

- The editor sends **graph ops** (`add_node`, `remove_node`, `connect`, `disconnect`, `set_param`, `rename`, ...) tagged with a base revision; the server applies them to its in-memory working copy and validates only the **dirty cone**: changed nodes plus everything downstream within the definition, plus instances of a changed definition and their downstream cones.
- Per-node results are memoised by `(component@version, evaluated params, input types)`. A param edit on one of 24 identical blocks invalidates one entry, not 24.
- Budget: P0–P6 under 50 ms for a 1,000-node graph on the incremental path; full validation on load under 500 ms. Responses carry the working revision number; the client discards stale responses.
- Cheap structural checks (port kind compatibility, fan-in) also run in the browser for instant drag feedback ([d10](d10-visual-editor.md) §5); the server is authoritative.
- P7 (dry-run) never blocks editing: it is triggered explicitly ("Verify") or automatically after 2 s of idle on graphs with custom nodes, runs as a sandbox job, and posts results over the existing WebSocket event channel.

## 12. Validation of imported and partial graphs

Graphs under construction are the normal case. Rules: unconnected required inputs make downstream types `?` (not cascading errors); a node's own param errors are reported once; the Problems list groups by root cause (an upstream dim error is shown once, with "affects 14 nodes downstream").

## 13. Dry-run: ground truth on meta tensors

The static validator is fast but can be wrong (a buggy shape rule, an unproven assumption, a custom node without a shape function). The dry-run instantiates the **generated module** ([d12](d12-codegen-and-sync.md)) without allocating real memory and runs a forward (and optionally backward) pass.

```python
import torch
from torch import nn

def dry_run(build_model, example_inputs: dict[str, tuple[tuple[int, ...], torch.dtype]]):
    with torch.device("meta"):                      # parameters created on meta: no memory, no init cost
        model: nn.Module = build_model()
    shapes: dict[str, list] = {}

    def hook(name):
        def _hook(mod, args, out):
            outs = out if isinstance(out, tuple) else (out,)
            shapes[name] = [(tuple(o.shape), str(o.dtype)) for o in outs if isinstance(o, torch.Tensor)]
        return _hook

    for name, mod in model.named_modules():
        if name:
            mod.register_forward_hook(hook(name))   # module names == MGIR node ids (d12 naming rule)

    inputs = {k: torch.empty(shape, dtype=dt, device="meta") for k, (shape, dt) in example_inputs.items()}
    saved_bytes = 0
    def pack(t):
        nonlocal saved_bytes
        saved_bytes += t.numel() * t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = model(**inputs)
    n_params = sum(p.numel() for p in model.parameters())
    return {"node_shapes": shapes, "params": n_params, "saved_activation_bytes": saved_bytes}
```

- Because generated attribute names equal node ids, hook results map straight back to canvas nodes.
- Meta tensors cover the concrete case (example bindings). For **symbolic** verification, the sandbox can run under `FakeTensorMode` with a `ShapeEnv` and dynamic dims, or call `torch.export.export(model, args, dynamic_shapes={...})` and read the resulting guards; both are internal or fast-moving APIs, contained in the sandbox image and pinned per PyTorch version.
- Ops that need real data (`.item()`, `nonzero`, data-dependent control flow in custom code) fail on meta. The dry-run then retries on CPU with small random tensors (example dims shrunk, for example `B=2, H=W=32`) under a time and memory limit; if that also fails, the error traceback is mapped to the node whose module raised it (`E-DRYRUN-001`).
- Disagreements between static inference and the dry-run raise `W-DRYRUN-101` and are logged for component maintainers; the platform's CI runs the dry-run over every component with randomised params to keep shape rules honest.
- It always runs in the sandbox ([d17](d17-security-and-isolation.md)), because generated modules may include custom code.

Intermediate *values* (the spec's "inspect intermediate outputs") use the same machinery with real tensors: a "probe" run on one real batch from a bound dataset records per-node statistics (shape, mean, std, min/max, NaN count, histogram) on CPU or a small GPU slot. The editor shows them on hover ([d10](d10-visual-editor.md)).

## 14. API and storage

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/model-studio/components` | Merged component catalog (manifests minus lowering internals) |
| `POST /api/v1/model-graphs` / `GET /{id}` / `GET /{id}/revisions/{rev}` | Create, read, read revision |
| `POST /api/v1/model-graphs/{id}/ops` | Apply graph ops to the working copy; returns new working revision and incremental diagnostics |
| `POST /api/v1/model-graphs/{id}/commit` | Freeze the working copy as an immutable revision (content hash) |
| `POST /api/v1/model-graphs/{id}/validate` | Full validation with optional `recipe_id`, `run_spec_id`, `targets` |
| `POST /api/v1/model-graphs/{id}/dry-run` | Async sandbox job; result via WebSocket and `GET /jobs/{id}` |
| `POST /api/v1/model-graphs/import` | Import from fx/export/HF/timm/torchvision ([d12](d12-codegen-and-sync.md)) |

Storage ([d16](d16-storage-and-experiments.md)): package metadata and revision rows in Postgres (`model_graph`, `model_graph_revision(hash, mgir_version, parent_rev, created_at)`), revision JSON in Postgres `jsonb` (graphs are small: a 1,000-node graph is a few hundred KB) with large attachments (custom code, imported weights) in object storage. The pipeline artifact kind `model_graph` resolves to `{graph_id, revision, hash}` and is accepted by the training stage's new `architecture` field.

## 15. Difficulty classification

| Capability | Class | Notes |
|---|---|---|
| MGIR schema, pydantic models, JSON Schema export, content hashing | Straightforward | |
| Structural and param validation, error catalogue, messages | Straightforward | Extends existing DAG validation ideas |
| Component manifests for ~150 core components with shape rules and lowering | Substantial engineering | Volume, plus keeping rules faithful to PyTorch (CI dry-run per component) |
| Symbolic shape inference with union-find + sympy, counterexample search | Substantial engineering | Known techniques; `floor`/mod reasoning is imperfect, mitigated by witnesses and dry-run |
| Broadcasting and variadic (`...`) unification with symbols | Substantial engineering | |
| Incremental validation within the latency budget | Substantial engineering | Memoisation and dirty-cone tracking |
| Fix suggestions (generic + manifest-provided) | Substantial engineering | Ranking good fixes needs iteration with users |
| Memory estimate (params/grads/optimizer exact; activations approximate) | Straightforward / Substantial | Params exact; activations need per-component `activation_saved` and calibration |
| Dry-run on meta tensors in sandbox | Straightforward | Real PyTorch feature; sandbox plumbing is in d17 |
| Symbolic verification via FakeTensor/`torch.export` guards | Substantial engineering | Internal APIs, version churn |
| Data-dependent control flow in the graph | Research (deliberately excluded) | Custom-code nodes instead |
| Static memory estimate accurate within ±10% across architectures and kernels (SDPA variants, fused ops, allocator fragmentation) | Research | Calibrated estimate plus measured feedback is the practical answer |
| Lowering the same MGIR to JAX/Flax with equivalent numerics | Substantial engineering per component; full parity is Research | Different RNG, init and layout conventions |

## 16. Open questions

1. Should the objective graph (losses) be a separate `kind` of MGIR package, or a definition inside the model package referenced by the recipe? Current lean: separate small package, so one architecture can be trained with several objectives.
2. How much of the MoE / dynamic routing family can be offered as opaque library components versus requiring custom code?
3. Do we expose `jagged` layout in v1, or treat variable lengths only through padding plus masks? Lean: padding plus masks in v1.
4. Expression grammar: allow user-defined helper functions in param expressions, or keep it closed? Lean: closed.
