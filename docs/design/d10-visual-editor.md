# D10: Visual editor design and interaction model

Purpose: define how users build, inspect and navigate model graphs (MGIR) in Model Studio, and the shared canvas framework that Data Studio reuses (spec deliverable 10, module B).

Status: draft. Slice 1 implemented 2026-12-18 in `frontend/src/pages/ModelStudio/` (route `/studio/models[/:graphId]`). Implemented: `@xyflow/react` canvas (v13 since 2026-12-29) as a controlled view of the MGIR document, backend-driven palette with search, inspector generated from each component's JSON Schema (expression toggle, fill-from-incoming-shape), shape labels on edges, problems panel with fix buttons, code and dry-run tabs, templates and saved graphs, undo/redo of whole-document snapshots. Slice 2 (2026-12-18): ELK layered layout in a Web Worker (`layout.js`, the old layered layout is the fallback); multi-select (Ctrl/Cmd-click, Shift-drag); Group moves the selection into a new definition and leaves one instance (boundary sources become typed inputs, used inside outputs become outputs); an instance can be opened for editing or expanded back in place; an Editing selector switches between the model, subgraphs and the loss graph, stored in `layout.$editing` (outside the content hash) so undo restores the view; a Loss button adds an objective graph typed from the model's output. Package definitions appear in the palette under Subgraphs. Slice 3 (2026-12-18, `feat/subgraph-collapse`): "Show inside" opens an instance in place on the parent canvas as an xyflow group node with the definition's nodes and edges read-only inside a dashed frame (Edit and Collapse in its header); nodes below the frame are pushed down for display only. The open set is view state per edited definition, not part of the document. The inspector of a reusable subgraph edits its parameters (name, int/float/bool type, default, description); renaming one rewrites `=expressions` and symbolic input dims inside the definition and the argument of every instance, and removing one drops the instance arguments. Slice 4 (`feat/studio-store`): the document and its history live in a Zustand store (`store.js`); each edit is reconciled into an Immer draft of the previous package, so history entries are the patches of the paths that changed (structural sharing, at most 200 entries), a node drag is one entry (begin/end gesture) and view changes (`$editing`) and save metadata stay out of the history. The `mgirOps.js` edit functions stay pure. Unit tests for the pure modules run with `npm test` (`frontend/tests/`, node:test) in the `frontend` CI job. Not yet: server-side graph ops from the patch stream, editing inside an open frame, the shared `graph-editor/` framework. The "Train ▸" button and the training-stage option exist (§14, as implemented).

Related: [d09-graph-ir.md](d09-graph-ir.md) (what the editor edits and how it is validated), [d12-codegen-and-sync.md](d12-codegen-and-sync.md) (graph ↔ code split view), [d11-data-pipeline-architecture.md](d11-data-pipeline-architecture.md) (data graphs in the same framework), [d13-training-execution.md](d13-training-execution.md) (training recipe and how a graph is trained), [d18-api-and-plugins.md](d18-api-and-plugins.md) (plugin components in the palette).

---

## 1. Starting point

- The frontend is React 19 + Vite + MUI 6, routed with `react-router-dom` (`/dashboard`, `/settings` in `frontend/src/App.jsx`).
- `reactflow@11` is already a dependency and is used once, in `frontend/src/pages/Dashboard/components/PipelineVisualizer.jsx`, to *display* the stage pipeline: nodes are positioned by dependency level with a hand-written column layout, edges are derived from artifact references, and broken/cyclic stages are outlined.
- Stage settings forms are rendered by `StageConfig.jsx` from backend-served field schemas (`text`, `number`, `select`, `multiselect`, `boolean`, `slider`, `artifact`), served by `stage_catalog.py`.
- There is no model editor, no undo/redo, no auto-layout library, no code editor.

What this design reuses: the "backend serves the schema, frontend renders it" pattern; the MUI theme and app shell; the field widgets of `StageConfig` (extracted into a shared form renderer); the WebSocket context for async results. What it adds: a shared graph-editor framework, the Model Studio page, and a graph artifact the training stage consumes.

## 2. Decisions

### 2.1 Canvas library

| Option | Pros | Cons |
|---|---|---|
| **React Flow / xyflow (`@xyflow/react` v12)** | Already used (v11) in the repo; React-native custom nodes (MUI inside nodes); handles, edges, minimap, controls, sub-flows (`parentId`), `onlyRenderVisibleElements`; large ecosystem; MIT | DOM/SVG rendering limits very large graphs; layout not included |
| Rete.js | Built for node editors with typed sockets; plugin architecture | Smaller ecosystem; React integration is a plugin; would be a second canvas library in the repo |
| LiteGraph.js (as in ComfyUI) | Canvas2D, fast for thousands of nodes | Not React; custom nodes drawn imperatively; MUI forms can't live in nodes; accessibility very poor |
| JointJS / GoJS | Mature diagramming | Commercial licences for full features; less idiomatic in React |
| Custom WebGL (e.g. Pixi) | Best raw performance | Months of work on text, hit-testing, accessibility |

**Recommendation: `@xyflow/react` v12** for Model Studio and, later, the pipeline/data editors. v12 is the renamed successor of the `reactflow` package already in use; it adds server-side-friendly node measurements, `parentId` sub-flows and better a11y defaults. The existing `PipelineVisualizer` stays on v11 until the shared framework is in place, then migrates (the API delta is small: import path, `parentNode` → `parentId`, `node.measured`). Performance limits are handled with level-of-detail rendering and collapsed subgraphs (section 11), not by switching to a canvas renderer.

### 2.2 Editor state

| Option | Notes |
|---|---|
| React Flow's internal `useNodesState` (as today) | Fine for display; but the MGIR document, not React Flow nodes, must be the source of truth |
| Redux Toolkit | Familiar; verbose for high-frequency drag updates |
| **Zustand + Immer patches** | xyflow itself uses Zustand; Immer `produceWithPatches` gives undo/redo and server op streams almost for free |

**Recommendation: Zustand store holding the MGIR working copy; React Flow is a controlled view derived from it.** Every edit is a *graph op* (the same vocabulary as `POST /model-graphs/{id}/ops` in [d09](d09-graph-ir.md) §14): the store applies it with Immer, records inverse patches for undo, and queues the op for the server. Positions live in the `layout` section, so dragging does not change the content hash or trigger validation.

### 2.3 Layout engine

| Option | Notes |
|---|---|
| dagre | Simple, fast, unmaintained, no ports, no compound nodes |
| **ELK (`elkjs`) layered** | Port-aware, orthogonal edge routing, compound (nested) nodes, layer constraints; runs in a Web Worker | Heavier (≈ 1 MB JS), more options to tune |
| Hand-written levels (current visualizer) | Good enough for 8 stages; not for 500 nodes with skips |

**Recommendation: ELK layered in a Web Worker**, direction top-to-bottom for model graphs (reads like architecture diagrams) and left-to-right for data graphs. Port order constraints (`FIXED_ORDER`) keep `a`/`b` inputs stable; skip edges get a lower priority so the main path stays straight and residuals route around it.

### 2.4 Parameter forms

| Option | Notes |
|---|---|
| `@rjsf/mui` (react-jsonschema-form) | Full JSON Schema; heavy and generic-looking; custom widgets possible |
| JSON Forms (`@jsonforms/material-renderers`) | Clean separation of schema and UI schema; another dependency, another style |
| **In-house renderer extracted from `StageConfig.jsx`, driven by JSON Schema + `ui` hints** | Same look as the existing dashboard; supports the subset components actually use; easy to add "value or expression" widgets |

**Recommendation: in-house renderer** for the JSON Schema subset used by component manifests (integer/number/string/boolean/enum, fixed-length int tuples, `oneOf` of scalar or tuple, nested objects one level deep). Anything outside that subset falls back to a Monaco JSON editor validated against the same schema. Every numeric field has an "expression" toggle (`=d_model * 4`) and, where the manifest has `x-infer-from`, an "auto" state that follows the incoming edge.

## 3. Screen layout

Route (MVP): `/studio/models` (list and templates) and `/studio/models/:graphId` (editor). Once the project-scoped shell from [d07](d07-module-architecture.md) (Frontend shell) exists, these move to `/p/:project/models` and `/p/:project/models/:graphId`. A "Model Studio" entry is added next to "Dashboard" in the app shell navigation.

```text
┌──────────────────────────────────────────────────────────────────────────────────────────────┐
│ ◧ Model Studio ▸ vision / resnet_stage   rev 12 ● unsaved   [✓ 0 errors 2 warnings] [Verify ▶] │
│ [Undo][Redo] [Layout] [Group] [Code ⇆] [Templates] [Import]      submodel: [model ▾]  [Train ▸] │
├───────────────┬──────────────────────────────────────────────────────────────┬───────────────┤
│ PALETTE       │ [Stage] [BasicBlock ✎] [+]                         tabs       │ INSPECTOR     │
│ 🔍 conv       │                                                              │ conv1 · Conv2d│
│ ▸ Recent      │        ┌────────┐                                            │ ─ Params ──── │
│ ▾ CNN         │        │ $in: x │ B×64×H×W                                   │ in_channels   │
│   Conv1d      │        └───┬────┘                                            │  [auto: 64]   │
│   Conv2d      │      ┌─────┴──────────────┐                                  │ out_channels  │
│   ConvTr2d    │  ┌───▼────┐          ┌────▼───┐                              │  [=out_ch ƒ]  │
│   MaxPool2d   │  │ conv1  │          │ proj   │ (enabled_if)                  │ kernel 3 ×3   │
│ ▸ Attention   │  │ 3×3 /2 │          │ 1×1 /2 │                               │ stride [=stride]│
│ ▸ Norms       │  └───┬────┘          └────┬───┘                              │ ─ Types ───── │
│ ▸ Activations │   bn1 → relu1 → conv2 → bn2 │                                │ x  B×64×H×W   │
│ ▸ Math        │      └────────┐   ┌────────┘                                 │ out B×128×H'×W'│
│ ▸ My blocks   │            ┌──▼───▼─┐                                        │ ─ Stats ───── │
│ ▸ Plugins     │            │  add   │  B×128×16×16                           │ params 73.7k  │
│ ▸ Custom code │            └───┬────┘                                        │ FLOPs 37.7M/x │
│               │              relu2 → $out:y                      ┌────────┐  │ ─ Problems ── │
│               │                                                  │minimap │  │ (none)        │
├───────────────┴──────────────────────────────────────────────────┴────────┴──┴───────────────┤
│ [Problems 2] [Shapes] [Probe] [Code] [History]                                                │
│ ⚠ W-STRUCT-101 BasicBlock › drop_old: output is never used           [Remove] [Go to]          │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

```mermaid
flowchart TB
  subgraph Shell[App shell: MUI AppBar + nav]
    subgraph Studio[ModelStudioPage]
      TB[Toolbar: revision, validation badge, actions]
      P[Palette]
      C[Canvas: xyflow]
      I[Inspector]
      BP[Bottom panel: Problems / Shapes / Probe / Code / History]
    end
  end
  Store[(Zustand graph store<br/>MGIR working copy + undo stack)]
  WS[[WebSocket events]]
  API[(FastAPI: /model-graphs, /model-studio/components)]
  P --> Store
  C <--> Store
  I <--> Store
  BP <--> Store
  Store -- graph ops --> API
  API -- diagnostics, inferred types --> Store
  WS -- dry-run / probe results --> Store
```

Panels are resizable and collapsible; the bottom panel and inspector can be docked right or bottom. The canvas always keeps at least 50% of the width.

### Window sizes

One layout stretches with the window; it changes structure only at the theme's breakpoints (`components/Navigation.jsx`):

| Window | Sidebar | List pane | Palette | Inspector | Toolbar |
|---|---|---|---|---|---|
| 1200 px and wider | column | column | column | column on the right | one row |
| 900 to 1199 px | column | column | column | below the content | wraps |
| 600 to 899 px | drawer | above the content | button that opens a sheet | below the content | wraps |
| under 600 px | drawer | above the content | button that opens a sheet | below the content | title, then a strip that scrolls sideways |

- Full-window pages use `fullBleedSx` (height `--page-height`, set by Navigation); pages of text and forms use
  `flowingBleedSx`, which scrolls with the page under 1200 px.
- Wide tables and strips scroll inside their own card, never the page. Heights use `dvh`, not `vh`.
- With a finger (`pointer: coarse`) controls are larger, one tap adds a palette item, and nothing depends on hover.
- `<PageHeading wrap="narrow">` lets a toolbar with many actions wrap under 1440 px.

## 4. Palette and component library browser

- **Source**: `GET /api/v1/model-studio/components` (manifests, [d09](d09-graph-ir.md) §9), cached with an ETag; plugin components appear without a frontend release.
- **Categories** (spec list): Linear & MLP · Convolution & pooling · Recurrent (RNN, GRU, LSTM) · Attention & Transformer · State space (S4/Mamba-style blocks) · Diffusion (UNet down/up/mid blocks, ResBlock with time embedding, timestep embedding, cross-attention) · Flow matching (velocity-field blocks, time conditioning) · Generative helpers (reparameterise, latent sampling, spectral norm wrappers) · Graph neural networks (message passing, GCN, GAT, global pooling) · Point cloud & spatial (PointNet set abstraction, kNN grouping, voxel conv) · Embeddings (token, positional, rotary, patch) · Normalisation · Activations · Losses (objective graphs only) · Math & tensor ops (add, mul, matmul, cat, split, reshape, permute, index, reduce) · Structure (Repeat, Scan, Input, Output, Constant) · My blocks (user definitions) · Plugins · Custom code.
- **Search**: client-side fuzzy search (e.g. `fuse.js`) over label, aliases (`fc` → Linear, `bn` → BatchNorm), category and summary. Typing on the canvas with nothing focused opens a **quick-add** popup at the cursor (like Blender/ComfyUI), with the same search.
- **Context-aware ranking**: when quick-add is opened by dropping an edge from a port onto empty canvas, results are filtered to components whose first input accepts that port's type, and ranked by co-occurrence statistics from templates (after `Conv2d`, suggest `BatchNorm2d`, `ReLU`).
- **Icons** (2026-12-27): the backend catalogs name an icon for every component (its category's, or its own `icon`),
  model template, pipeline stage and template, and data-pipeline step (`StepDef.icon`, else its category's). The drawings
  are in `frontend/src/components/ui/designIcons/`; `tests/api/test_catalog_icons.py` fails when a named icon has none.
- Each palette entry has a hover card: summary, ports with types, key params, docs link, "used in templates: …".
- Disabled entries ("coming soon", or not supported by the selected backend target) are shown greyed with a reason, matching the stage catalog's `disabled` convention.

## 5. Ports, connections and live feedback

**Port kinds** are colour- and shape-coded (colour is never the only cue): tensor (circle), tensor tuple/state (double circle), optional (hollow), scalar (diamond), struct such as a GNN batch (square). The port tooltip shows the declared or inferred type, symbolic and concrete: `x: float32 [B, T, d_model] = 32×256×256`.

**Connection rules**, checked in two tiers:

1. **Instant (browser, `isValidConnection`)**: kind compatibility, no fan-in on an occupied input (dropping replaces the edge after confirmation with a shift-modifier), no self-loop, no cycle (incremental reachability check on the definition), dtype *class* compatibility (integral vs floating), rank compatibility when both ranks are known.
2. **Authoritative (server, incremental validation)**: full symbolic shape unification. Result arrives in ≈ 50–150 ms and decorates the new edge.

While dragging a connection, every candidate input port is highlighted green (compatible), amber (compatible with assumptions or would need an adapter), or red (incompatible), with the reason on hover: "expects `[…, 256]`, got `[B, T, 512]`". Dropping on an amber/red port is allowed (users build incrementally) but produces a diagnostic with quick fixes, e.g. "Insert Linear(512 → 256)".

**Edge shape badges**: each edge carries a compact label with the tensor type, toggled between symbolic (`B×T×C`) and concrete under example bindings (`32×256×256`), plus dtype if it differs from the graph default. Error edges are red with a ⚠ badge; edges carrying assumptions show a dotted underline. Optional: edge stroke width ∝ log(numel) to show where memory goes. Badges hide below a zoom threshold (section 11).

## 6. Inspector panel

For the selected node:

- **Header**: id (renameable; rename is an op that preserves `uid`), component and version, category colour, docs link.
- **Params**: generated form (section 2.4), with inline validation messages from `E-PARAM-*` diagnostics. Fields bound to definition parameters show `ƒ` and the expression; "auto" fields show the inferred value.
- **Types**: each input and output port with symbolic and concrete type; "why this shape?" expands the derivation chain (which rule, which bindings).
- **Stats**: parameter count, FLOPs per sample, activation bytes at example bindings.
- **Problems**: diagnostics for this node with fix buttons.
- **Code**: the generated lines for this node (read-only snippet from the code map, [d12](d12-codegen-and-sync.md) §5).
- **Probe**: if a probe run exists, per-output statistics (mean, std, min, max, NaN/Inf count, histogram sparkline).

For multi-selection: common params editable together (e.g. set `dropout` on all selected `Dropout` nodes), total params, and "Group into subgraph". For an edge: source/target ports, type, assumptions, "Insert node on edge". For empty selection: the definition's params, inputs/outputs declaration, symbols and example bindings.

## 7. Subgraphs (definitions and instances)

- **Create**: select nodes → `Ctrl+G` ("Group"). The editor computes boundary ports: each distinct value entering the selection becomes an input port, each value used outside becomes an output port. It creates a definition, replaces the selection by one instance node, and promotes params on request ("make `out_channels` a block parameter" turns literal values that are equal across the selection into a definition param).
- **Collapse / expand inline** (as implemented, read-only: edits happen in the definition's own view): an instance can be expanded in place, rendered as an xyflow group node (`parentId`) with the definition's nodes inside a translucent frame. Edits inside an expanded instance edit the **definition** (all instances change); the frame shows "editing BasicBlock (3 instances)".
- **Open as tab**: double-click opens the definition in its own canvas tab (breadcrumb `Stage › BasicBlock`). Tabs are definitions, not instances.
- **Make unique**: forks the definition for one instance (`BasicBlock_2`), for "this block is different".
- **Repeat**: a `Repeat` node shows the body name and `×N` badge; expanding shows the first instance with a "×N" stack shadow, never N copies.
- **Ungroup**: inlines an instance's nodes back into the parent definition.
- **Save to library**: publishes a definition to "My blocks" (user/org scope) as a reusable component with its own version.

## 8. Residual, skip and multi-I/O UX

- **Wrap in residual**: select a linear chain → command "Wrap in residual" inserts an `add` after the chain and a skip edge from the chain's input. If the chain changes shape, the editor offers a projection on the skip path (1×1 conv for `[B, C, H, W]`, Linear for `[…, C]`) and shows the diagnostic otherwise. Variants: "Wrap in pre-norm residual" (adds a norm at the start), "Gated residual".
- **Skip/long connections** (U-Net): drag from any output port to any later input; ELK routes them on the side with lower priority; the user can mark an edge as `skip` (stored in `layout`, purely visual) to render it as a curved dashed arc that does not affect layering.
- **Highlight path**: hovering an `add` or `cat` highlights both incoming paths back to their common ancestor, which makes residual structure readable in dense graphs.
- **Multi-input nodes** list ports top-down in declared order; variadic inputs (`cat`) show a "+" port that adds `xs.N`; order is editable by dragging port labels.
- **Multi-output nodes** (`split`, `chunk`, LSTM `(out, (h, c))`) expose one port per output; tuple outputs can be "unpacked" into separate ports or passed as a tuple.
- **Definition inputs/outputs** are special nodes (`$in:x`, `$out:y`) placed at the top/bottom; adding one opens a small type editor (dtype, symbolic shape with autocomplete of declared symbols).

## 9. Editing mechanics

**Undo/redo**: each user gesture is one transaction of graph ops (dragging 20 nodes = one entry; "Wrap in residual" = one entry). The stack stores Immer inverse patches; layout-only changes are undoable but do not hit the server. Undo across a server-rejected op rolls back locally and shows the reason.

**Copy/paste**: copying serialises the selected nodes, internal edges and referenced definitions to the clipboard as MGIR JSON (`application/x-mgir+json` plus plain JSON text). Pasting assigns fresh `uid`s, de-duplicates `id`s (`conv1` → `conv1_1`), and imports definitions that don't exist in the target package (with a conflict prompt if a different definition with the same name exists). Paste across browser tabs and between packages works because it is just JSON. Pasting Python text with a `nn.Module` class offers "Import as graph" ([d12](d12-codegen-and-sync.md) §8).

**Keyboard shortcuts** (shown in a `?` overlay; all rebindable):

| Keys | Action |
|---|---|
| `Space` / `/` | Quick-add component at cursor |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / redo |
| `Ctrl+C` / `Ctrl+V` / `Ctrl+D` | Copy / paste / duplicate |
| `Del` / `Backspace` | Delete selection (edges reconnect through single-in/single-out nodes with `Ctrl+Del`) |
| `Ctrl+G` / `Ctrl+Shift+G` | Group into subgraph / ungroup |
| `Enter` / `Esc` | Open definition tab / back to parent |
| `L` | Auto-layout (selection or whole definition) |
| `F` | Fit view to selection |
| `Tab` / `Shift+Tab` | Next/previous node in topological order |
| Arrow keys | Move to connected node (up = producer, down = consumer); with `Alt`, nudge position |
| `C` | Connect: pick source port then target from a searchable list (keyboard-only connect) |
| `R` | Wrap selection in residual |
| `Ctrl+K` | Command palette (all actions, search nodes by id) |
| `Ctrl+E` | Toggle graph ⇆ code split |
| `Ctrl+Enter` | Verify (dry-run) |

**Minimap** (xyflow `MiniMap`): nodes coloured by category, errors in red, viewport rectangle draggable; clicking a diagnostic pans the main view.

**Auto-layout behaviour**: new nodes are placed next to their source port; full layout is explicit (`L`) so the user's arrangement is not destroyed; imported graphs and templates are laid out once on import. Layout is computed per definition (nested definitions are laid out independently and their size used for the parent's group node).

## 10. Graph ⇆ code split view

- `Ctrl+E` splits the canvas with a Monaco editor (`@monaco-editor/react`) showing the generated PyTorch for the current definition ([d12](d12-codegen-and-sync.md)).
- **Selection sync**: selecting a node highlights its member line in `__init__` and its statement in `forward` (from the code map); moving the cursor in code selects the corresponding node.
- **Modes**: *View* (default, read-only, regenerated on every committed graph change) and *Edit*. In edit mode, the graph becomes read-only for that definition (soft lock), and "Apply" parses the code back ([d12](d12-codegen-and-sync.md) §6): supported changes become graph ops shown as a diff (added/removed/changed nodes highlighted on the canvas) for the user to accept; unsupported regions become custom-code nodes, which the diff states explicitly.
- **Custom-code nodes** open in a Monaco tab with a locked header showing the declared signature, and a side form to edit ports. Python intelligence (completion, hover, diagnostics) comes later from a language server (e.g. basedpyright) running in the sandbox and bridged with `monaco-languageclient` over WebSocket; v1 offers syntax highlighting plus server-side `ruff check` diagnostics on save.

## 11. Large-graph performance (1,000+ nodes)

Targets: 60 fps pan/zoom at 1,000 visible nodes, interactive (< 100 ms response to a param edit) for packages totalling 10,000 nodes across definitions (e.g. an imported 70-layer model expanded).

| Technique | Detail |
|---|---|
| Hierarchy first | Imported and templated models open with definitions collapsed: a Llama-style model is ~10 top-level nodes with `DecoderLayer ×32`. Only what is open is in the DOM. |
| Viewport culling | `onlyRenderVisibleElements` in xyflow. |
| Level of detail | Three zoom tiers: full nodes (params inline, badges); compact (label + ports); far (coloured rectangles, no handles, no edge labels, straight edges). Implemented in custom node components reading a zoom selector. |
| Render isolation | Custom node components are `React.memo`'d and subscribe to their own slice of the store (selector by node uid), so editing one node re-renders one node. Diagnostics and inferred types are stored in maps keyed by uid, not inside node objects. |
| Off-main-thread work | ELK layout and fuzzy search index in Web Workers; validation on the server. |
| Batched updates | Server diagnostics are applied in one store update per response; edge badges update via a keyed map. |
| Edge cost | Skip edges use simple bezier paths; orthogonal routing only when the user requests "tidy layout". |

If profiling shows DOM limits for flat graphs beyond ~3,000 visible nodes, a fallback "overview" mode renders the definition with a Canvas2D/WebGL layer (read-only, click-to-zoom into the DOM editor). That is deferred until measured need.

## 12. Templates, import and the task wizard

### 12.1 Templates gallery

Curated MGIR packages, each with description, parameter presets, expected input types and a recommended recipe: MLP classifier/regressor · LeNet/ResNet-18/34 · U-Net (segmentation) · ViT-Tiny · TinyGPT (the [d09](d09-graph-ir.md) §5.2 example, replacing the current `n_layer/n_head/n_embd` path) · BERT-mini encoder · LSTM/GRU seq2seq · Temporal ConvNet for time series · VAE (conv) · DCGAN (generator + discriminator submodels) · DDPM UNet denoiser · Flow-matching velocity MLP/UNet · GCN/GAT node classifier · PointNet classifier · Mamba-style SSM block (library component with selective scan). Templates are ordinary packages: "Use template" copies one into the project.

> As implemented (B7, ISS-0590): `templates_language.py` adds Tiny GPT, a tiny Llama-style decoder (RMSNorm, RoPE,
> SwiGLU, grouped-query attention), a Mamba language model, a mixture-of-experts decoder (the blocks' load-balancing
> losses summed into an `aux_loss` output), a BERT-style masked-LM encoder and ViT-Tiny (width 192, 12 layers, 3 heads;
> 4 x 4 patches of a 32 x 32 image). The language models take int64 tokens `[B, T]` with `T` up to 128, have an
> 8000-token vocabulary (enough for a tokenizer of that size or the byte codec) and tie their head to the embedding.
> C4 (ISS-0594) adds `transformer_seq2seq`, a small "Attention Is All You Need" encoder-decoder (post-norm, ReLU,
> sinusoidal positions, source and target embeddings and the head sharing one weight; for the `seq2seq` program), and
> `image_question_classifier`, a two-input image + question model (for the `records` program, `input_map`; both this and the next are in the `modelwright-vision` plugin).
> `image_captioner` (2026-12-27) reads a picture's patches and writes a caption, also with the `seq2seq` program.
> `graph_node_classifier` (GATv2) and `graph_transformer` (2026-12-27) answer per node and per graph, with the `records`
> program; their layers are in the `modelwright-graph` plugin and work on dense, padded graphs.
> `video_question_answerer` (2026-12-28) reads the cubes of a short clip and a question, and writes the answer, with the
> `seq2seq` program.
>
> `templates_modern.py` (2026-12-27) adds `looped_transformer`, `latent_moe_decoder` (latent attention with
> mixture-of-experts blocks), `differential_transformer`, `hybrid_mamba` (Mamba and attention blocks) and `tiny_dit`, a
> diffusion Transformer over 32 x 32 images for the `diffusion` and `flow_matching` programs, now in the `modelwright-generative` plugin. `video_dit` (2026-12-28) does
> the same for clips: a 3D convolution cuts them into cubes, attention runs over space and time together, and
> `pack.vision.UnpatchifyClip@1` lays the cubes out as a clip again. `looped_video_dit` runs one DiT block several times
> instead of several blocks once (`pack.diffusion.LoopedDiT@1`). `video_vae` squeezes a clip into a small grid of numbers,
> and `latent_video_dit` generates such grids (d13, latent space). `video_enhancer` and `video_editor` have further inputs,
> a source clip and an instruction (d13, conditions). The video templates live in the `modelwright-video` plugin, which also has
> the ones that work on tokens: `video_tokenizer` with `pack.quant.FiniteScalar@1`, `video_token_writer`,
> `masked_video_generator` and `video_world_model` (d13, tokens). The `modelwright-audio` plugin has the ones that make sound:
> `audio_dit` and `sound_effects` (d13, sound). It also makes sound as tokens: `neural_codec` (waveforms, with
> `core.nn.ConvTranspose1d@1`), `sound_tokenizer` (spectrograms) and the writers `sound_token_writer`, `speech_writer`,
> `music_writer` and `speech_translator`. It has `speech_recognizer`, `speech_ctc` and `score_writer` (d13, CTC), and `joint_av_writer`,
> which writes a clip with its sound. `templates_multimodal.py` of the `modelwright-generative` plugin has those for several kinds of data at once: `picture_tokenizer`, the writer
> `unified_writer`, the filler `multimodal_filler`, and `unified_flow`, which keeps the patches of
> its joint sequence with `core.tensor.narrow@1` (d13, several modalities).

### 12.2 Import

| Source | How | Result |
|---|---|---|
| torchvision | `torchvision.models.get_model(name, weights=None)` in the sandbox, fx import | Fully visual (torchvision models trace cleanly) |
| timm | `timm.create_model(name, pretrained=False)`, fx import with timm blocks as leaves when tracing fails | Mostly visual; some blocks become `external` nodes |
| Hugging Face | Build from config on the meta device; trace with `transformers.utils.fx.symbolic_trace` for supported architectures, else per-layer `external` nodes | Top-level structure visual; attention internals often opaque |
| Python file / pasted class | libcst parse of the supported subset, fx trace otherwise ([d12](d12-codegen-and-sync.md)) | Visual where possible, custom nodes elsewhere |
| ONNX (later) | Graph import as primitive ops, regrouped by name scopes | Low-level, for inspection |

The import dialog shows a preview: how many nodes are visual vs opaque, and which pretrained weights can be bound (state-dict keys are preserved, [d12](d12-codegen-and-sync.md) §8). All imports run in the sandbox ([d17](d17-security-and-isolation.md)) because constructing a model executes library and possibly remote code (`trust_remote_code` is off by default).

### 12.3 Task wizard

A first-run dialog (also reachable from "New model") that turns a goal into a starting graph:

```text
Step 1  Modality     ( ) Language  ( ) Vision  ( ) Audio  ( ) Multimodal  ( ) Tabular  ( ) Time series  ( ) Graph  ( ) 3D / point cloud
Step 2  Task         ( ) Classification  ( ) Regression  ( ) Sequence prediction  ( ) Generation
                     ( ) Segmentation  ( ) Detection  ( ) Representation learning
Step 3  Data         [Bind dataset ▾]  → input types inferred from the dataset schema (d11), e.g. image uint8 [3, H, W], label int64 []
Step 4  Start from   suggested templates ranked for (modality, task, data size), or "Blank with input/output only"
Step 5  Head & size  number of classes (from dataset labels), size preset (tiny / small / base) → parameter count and memory estimate shown live
```

The wizard's output is a package plus a *suggested* training recipe (loss, metrics, optimizer defaults) handed to Training Studio ([d13](d13-training-execution.md)); the architecture itself never contains the optimizer or loss weights. Mapping table examples: (vision, classification) → ResNet-18, ViT-Tiny; (vision, segmentation) → U-Net; (language, generation) → TinyGPT, or import a pretrained HF model; (tabular, regression) → MLP; (graph, classification) → GCN; (vision, generation) → DDPM UNet, DCGAN, VAE. Detection is offered through imported torchvision detection models (largely `external` nodes) because their post-processing is not graph-shaped.

## 13. Multi-model setups

MGIR packages expose named **submodels** ([d09](d09-graph-ir.md) §5.3). The editor shows them as a submodel switcher in the toolbar and as a **package overview** canvas: one card per submodel with its interface (inputs/outputs), parameter count, and "contract" arrows declared by the chosen training program.

```text
┌ Package overview: dcgan ───────────────────────────────────────────────┐
│  ┌───────────────┐   G(z): B×3×64×64   ┌──────────────────┐            │
│  │ generator     │ ──────────────────▶ │ discriminator    │ → score B×1│
│  │ z: B×128      │   (contract from    │ x: B×3×64×64     │            │
│  │ 3.6M params   │   gan program)      │ 2.8M params      │            │
│  └───────────────┘                     └──────────────────┘            │
│  real images (dataset) ───────────────▶ discriminator.x                │
└────────────────────────────────────────────────────────────────────────┘
```

- Contract arrows are not graph edges; they are type checks between submodel interfaces that the training program declares (GAN: `generator.out` → `discriminator.x`). They turn red when incompatible.
- **Diffusion**: one `denoiser` submodel; the noise scheduler, timestep sampling and sampler (DDPM/DDIM) are configured in the recipe panel, which the overview shows as a non-editable "training-side" card linking to Training Studio. Flow matching is the same with a velocity-field submodel and an interpolant setting.
- **VAE**: one submodel with methods `encode`, `decode`, `forward`; the overview lists methods, and each method opens as a tab sharing members with `forward`.
- **EMA/teacher copies** are not separate graphs: they are recipe options that clone a submodel at runtime.

## 14. Integration with the existing dashboard

1. **Navigation**: add `/studio/models` and `/studio/models/:graphId` routes in `App.jsx`; add "Model Studio" to the shell nav.
   **As implemented (2026-12-18, UI redesign phase 1):** the shell is a macOS-style source list whose sections (Data, Build, Train, Ship) and rows live in `frontend/src/navigation/sections.js`; each dashboard tab has its own row and URL (`/dashboard?tab=runs`). Since 2026-12-29 a page that belongs to a row (Compare and Checkpoints to Runs, Components to Model Studio, Monitoring to Deployments) is one of the row's `children`, shown indented under it while either is open (ISS-0678). Theme tokens (light and dark) are in `components/Theme.jsx`. Phase 2 added shared page pieces in `components/ui/` (StatusDot and the status tone map in `status.js`, ToolbarActions which portals page actions into the shell toolbar, StatTile, Panel) and an Overview page (`/overview`) as the project home. Phase 2c made Datasets a list with a preview (`FileDetails`, shared with the Artifacts tab) and Settings a preferences window whose section list reuses the sidebar row (`SourceListRow`). Settings renders `GET /settings/catalog` (`core/platform/settings_catalog.py`): the effective `backend/.env` configuration, read-only, by section and group; the UI keeps only the picture for each section's icon key (ISS-0060). The projects home starts a project from templates served by `GET /projects/templates` (`core/tenancy/project_templates.py`: the page a new project opens on and an optional builder stage); the UI holds no template data.
2. **Artifact**: a committed model graph revision is an artifact of kind `model_graph` (`{graph_id, revision, hash}`), listed by the existing `ArtifactSelect` component once the artifact resolver knows the kind.
3. **Training stage**: `stage_catalog.py::_training` gains a model family option "Custom graph (Model Studio)" and an `architecture` field of type `artifact` with `accept: ["model_graph"]`. For this option, the `n_layer/n_head/n_embd` advanced fields are hidden. The run is executed by the generic runner of [d13](d13-training-execution.md); as a transitional step, language-model graphs whose submodel matches the contract `tokens int64 [B, T] → logits [B, T, V]` (TinyGPT) can be wrapped and trained by the existing LM path, replacing only `core/engines/ml/modalities/text/trainer.py::_build_model`.
4. **"Train ▸" button** in Model Studio opens the pipeline builder pre-filled with a training stage pointing at the current revision (committing first if needed).
5. **Shared framework**: the canvas, palette, inspector shell, undo stack, layout worker and shortcut system live in `frontend/src/graph-editor/` and are parameterised by a graph-type adapter (`modelGraphAdapter`, `dataGraphAdapter`). Data Studio ([d11](d11-data-pipeline-architecture.md)) uses the same framework with dataset-typed ports.
**As implemented (2026-12-18).** Items 3 and 4 differ from the plan above:

- The training stage's "Custom graph (Model Studio)" family (`model_type: graph`) uses a `model_graph` **select** whose options come from `GET /model-graphs` (catalog keys `optionsUrl`, `optionsValue`, `optionsLabel`), not an `artifact` field with `accept: ["model_graph"]`. The artifact kind (item 2) was added on 2026-12-18 as a **Model Graph** pipeline stage (`model_graph`, `core/engines/model_studio/pin.py`): it validates a saved graph and pins one revision, producing a `model_graph` artifact `mg_<id>@sha256:<hash>`; the training stage's `graph_artifact` field (`artifact`, `accept: ["model_graph"]`) takes it, is wired from the nearest upstream Model Graph step when empty, and wins over the `model_graph` select, which is no longer required. `graph_revision` pins a revision; when it is empty, the saved working copy is trained and the trained revision's hash is recorded in the result and in `graph.json`.
- Catalog fields may carry `showWhen: {field: [values]}`. LM-only fields (`init`, `model_name`, `max_length`, `n_layer`, `n_head`, `n_embd`) are shown for `gpt`/`bert`, and graph-only fields (`model_graph`, `graph_task`, `target_column`, `optimizer`, `weight_decay`, `scheduler`, `grad_clip`, `early_stopping_patience`, `validation_split`) for `graph`. Hidden fields are not validated.
- "Train" saves the graph (only when it has unsaved changes), leaves a one-time prefill in localStorage (`modelwright.builder.prefill`: `{type: "training", config: {model_type: "graph", model_graph}}`), selects the builder tab and opens `/dashboard`. The builder reads the prefill when it mounts and clears it.

6. **Field renderer**: the widgets inside `StageConfig.jsx` are extracted into `frontend/src/components/forms/` and reused by both the stage builder and the inspector.

## 15. Collaboration (later)

- v1: single editor per package; others open read-only with a "being edited by …" banner (server-side soft lock with heartbeat).
- Built instead (2026-12-19, ISS-0121): server-ordered JSON GraphOps over a WebSocket room, last writer wins per node field, validated per batch ([d21](d21-screen-api-contracts.md) CoEditing). The CRDT plan below stays for offline editing.
- Earlier plan: real-time co-editing with a CRDT (Yjs) over the MGIR working copy: nodes, edges and params mapped to `Y.Map`s keyed by uid, layout in a separate `Y.Map` (frequent, low-value updates). The server joins the room as a peer that validates and commits revisions. Presence (cursors, selections) via the Yjs awareness protocol. Comments pinned to node uids. Graph ops remain the unit of history so undo stays per-user.
- Difficulty: CRDT for the graph is Substantial engineering; merging concurrent structural edits that are each valid but jointly invalid (two users connecting into the same input) is handled by validation, not by the CRDT.

## 16. Accessibility

- Canvas alternatives: an **outline view** (tree of definitions → nodes in topological order with types) that supports every editing action via forms and the command palette; screen-reader users can build a graph without the canvas.
- Keyboard: full navigation and connection by keyboard (section 9); visible focus rings on nodes, ports and edges; xyflow v12 node `ariaLabel`s generated from id, component and output type ("conv1, Conv2d, output 8 by 128 by 16 by 16").
- Status is never colour-only: error/warning icons and patterns on edges; port kinds use shape as well as colour; a high-contrast theme and colour-blind-safe category palette.
- Live regions announce validation results ("2 new errors") politely, not on every keystroke.
- Respect `prefers-reduced-motion` (no animated edges, which the current visualizer uses by default).
- Zoom and font size follow browser settings; minimum target size 24 px for handles at default zoom.

## 17. Difficulty classification

| Capability | Class |
|---|---|
| xyflow canvas with custom nodes, palette, inspector, minimap, shortcuts | Straightforward |
| Schema-driven param forms with expression and auto fields | Straightforward |
| Undo/redo via Immer patches and op transactions; copy/paste as MGIR JSON | Straightforward |
| ELK layout in a worker with ports, compound nodes and skip-edge priorities | Substantial engineering (tuning) |
| Live connection feedback (two-tier) and edge shape badges | Substantial engineering (depends on d09 incremental validation) |
| Subgraph create/expand/open-as-tab/make-unique with correct boundary port inference | Substantial engineering |
| 1,000+ node performance with LOD and render isolation | Substantial engineering |
| Graph ⇆ code split view with selection sync | Substantial engineering (code map from d12) |
| Import from torchvision/timm/HF with visual preview | Substantial engineering (d12 importers) |
| Task wizard with template ranking | Straightforward (rules) → Substantial if learned from usage |
| Probe (intermediate outputs on a real batch) | Substantial engineering (sandbox job + streaming stats) |
| Real-time collaboration | Substantial engineering |
| Fully accessible graph editing (outline view parity) | Substantial engineering |
| Automatically "good" layouts for arbitrary large imported graphs that humans find readable | Research-adjacent (heuristics; no known general solution) |

## 18. Open questions

1. Should the bottom "Shapes" panel offer a table of all tensors sorted by size (memory hotspots) as the default view for large models?
2. Is one global example binding set enough, or do users need named binding profiles (train: `T=2048`, inference: `T=1`)? Lean: named profiles, with one active.
3. How far should quick-add ranking go (static co-occurrence vs learned from the user's own graphs)?
