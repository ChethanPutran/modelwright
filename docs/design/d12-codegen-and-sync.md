# D12: Code generation and graph ⇆ code synchronisation

Purpose: define how MGIR graphs become clean, modular PyTorch, how users export and edit that code, how edits flow back into the graph, and how existing PyTorch models are imported (spec deliverable 12, module D).

Status: draft. Slice 1 implemented 2026-12-18 in `backend/src/backend/core/engines/model_studio/codegen.py`: one-way MGIR → `model.py` (one class, `build_model()`), deterministic, node-per-variable, a code map of member and forward lines. It uses string templates checked with `ast.parse` instead of libcst + ruff (ISS-0035). Not yet: project export, parse-back and sync, import.

Related: [d09-graph-ir.md](d09-graph-ir.md) (MGIR, component lowering templates, dry-run), [d10-visual-editor.md](d10-visual-editor.md) (split view, import dialog), [d13-training-execution.md](d13-training-execution.md) (consumes the generated package; `train.py` comes from the recipe), [d17-security-and-isolation.md](d17-security-and-isolation.md) (all user code and imports run in the sandbox), [d18-api-and-plugins.md](d18-api-and-plugins.md) (plugin lowering templates).

---

## 1. Starting point

- `core/pipeline/engine/code_generator.py` (`PipelineCodeGenerator`) generates a Python script that runs a *pipeline* through the engine. It is string-template based and unrelated to model code; it stays as is.
- Models are built inside `core/engines/ml/modalities/text/trainer.py::_build_model` from `GPT2Config`/`BertConfig` numbers. There is no model source code to show or export.
- No libcst, ruff-as-library, Monaco or import tooling exists in the repo yet.

The proposed implementation lives in `backend/src/backend/core/model_graph/codegen/` (emission, formatting, code map, project export) and `core/model_graph/importers/` (libcst parse-back, fx/export import), both introduced by this design.

## 2. Principles

1. **Generated code must look hand-written**: one `nn.Module` class per MGIR definition, members in `__init__`, straight-line `forward`, real PyTorch layers (`nn.Conv2d`, not wrappers), type hints and shape comments. No runtime dependency on the platform.
2. **Deterministic**: the same graph revision (content hash) always produces byte-identical code, so code can be cached, diffed, reviewed and hashed into the reproducibility record ([d16](d16-storage-and-experiments.md)).
3. **Traceable**: every generated member and statement maps back to a node `uid` (code map), so the editor can sync selection and the parser can recognise edits.
4. **Honest about limits**: arbitrary Python cannot always be represented as a graph. What is not representable is kept verbatim in custom-code nodes, never silently dropped or approximated.
5. **State-dict compatibility**: attribute names equal node ids, so checkpoint keys are stable (`blocks.0.attn.qkv.weight`) and imported models keep their original keys, letting pretrained weights load without remapping.

## 3. Generation pipeline

```mermaid
flowchart LR
  A[MGIR revision] --> B[Resolve<br/>params, enabled_if,<br/>component versions]
  B --> C[Plan<br/>one class per definition,<br/>topological statement order]
  C --> D[Emit libcst trees<br/>from lowering templates]
  D --> E[Format<br/>ruff format + ruff check --fix I]
  E --> F[Code map<br/>uid → file, line ranges]
  F --> G[(Generated package<br/>content-addressed by graph hash + generator version)]
```

**Emission technique alternatives**

| Option | Pros | Cons |
|---|---|---|
| String templates (Jinja2) | Simple, readable templates | Easy to emit invalid Python; escaping and indentation bugs; hard to attach comments to specific nodes |
| `ast` + `ast.unparse` | Always syntactically valid | Drops comments; unparse formatting is not stable across Python versions |
| **libcst** | Concrete syntax tree with comments and whitespace; `libcst.helpers.parse_template_expression/statement` fill `{placeholders}` with nodes; same library used for parse-back; `PositionProvider` gives line ranges for the code map | Slower than strings (irrelevant at this scale); verbose node construction |

**Recommendation: libcst for both emission and parsing**, followed by `ruff format` (black-compatible, very fast) with a pinned ruff version and fixed config (line length 100, double quotes) and `ruff check --select I --fix` for import sorting. Component lowering templates ([d09](d09-graph-ir.md) §9: `member` and `call` strings) are parsed once per component version with `parse_template_expression` and cached.

**Determinism rules**

- Definitions are emitted in dependency order with ties broken by name; nodes in topological order with ties broken by the order in the definition's `nodes` list (which the editor preserves and which is part of the content hash).
- Imports are collected as a set and sorted by ruff.
- The file header contains the package name, revision hash and generator version, never a timestamp.
- Floats are emitted with `repr` (shortest round-trip form); tuples always as tuples.
- The generator version is part of the cache key; a generator upgrade that changes output is a visible, tested event (golden files).

## 4. Naming and module hierarchy

| MGIR concept | Generated Python |
|---|---|
| Definition `BasicBlock` | `class BasicBlock(nn.Module)` in `components/basic_block.py` (snake_case file per definition; small definitions may be grouped by the user setting `module: "blocks"`) |
| Definition params | `__init__` keyword arguments with defaults and type hints; stored as attributes only if used in `forward` |
| Node `conv1` (component) | `self.conv1 = nn.Conv2d(...)` |
| Node `block1` (instance of a definition) | `self.block1 = BasicBlock(...)` |
| `Repeat` node `blocks` | `self.blocks = nn.ModuleList([TransformerBlock(...) for _ in range(n_layers)])` and a `for` loop |
| Stateless function component (`add`, `cat`, `gelu` functional form) | Inline expression in `forward` (`a + b`, `torch.cat([...], dim=1)`); no member |
| Value produced by node `x` | Local variable named after the node id (`conv1 = self.conv1(x)`); multi-output nodes use `<id>_<port>` |
| `enabled_if` | Member is `nn.Identity()` when disabled; for definitions the condition is emitted in `__init__` (`... if cond else nn.Identity()`) |
| `shares` | As implemented: ties the node's `weight` to the named node's (`mgir_tie_weights` after member creation; d09 §8) |
| `ties` | `self.head.weight = self.tok_emb.weight` after member creation |
| Submodel `model` | `model.py` with `build_model(**overrides) -> nn.Module`; multi-network packages expose `build_generator()`, `build_discriminator()` and a `SUBMODELS` registry |
| Library component with source template (`CausalSelfAttention`) | Source copied into `components/<library>/attention.py` with its licence header |
| Custom-code node | User source copied verbatim to `custom/<name>.py`, imported and instantiated like a component |
| External node | `from timm.layers import ...` import and constructor call; package pinned in `pyproject.toml` |

Naming collisions with Python keywords or `nn.Module` attributes (`training`, `forward`, `parameters`) are prevented at the IR level (node id validation) rather than renamed during generation, so names are stable.

Variable naming trade-off: one variable per node (`bn1 = self.bn1(conv1)`) is slightly more verbose than reusing `x`/`h`, but makes every statement traceable to a node and makes parse-back unambiguous. A "compact" style that reuses `h` along linear chains is offered for **export only** and is marked as not round-trippable.

## 5. Generated code for the d09 examples

### 5.1 ResNet basic block (`resnet_stage`, [d09](d09-graph-ir.md) §5.1)

```python
# components/basic_block.py
# Generated from MGIR package "resnet_stage" (rev sha256:3f9a1c…, generator 0.1.0).
# Edits are synced back to the graph when they stay within the supported subset (see README).
from __future__ import annotations

import torch
from torch import nn


class BasicBlock(nn.Module):
    """ResNet basic block (He et al. 2016), post-activation.

    x: [B, in_ch, H, W] -> y: [B, out_ch, floor((H - 1) / stride) + 1, floor((W - 1) / stride) + 1]
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        use_proj = stride != 1 or in_ch != out_ch
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)  # mgir:n1
        self.bn1 = nn.BatchNorm2d(out_ch)  # mgir:n2
        self.relu1 = nn.ReLU()  # mgir:n3
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)  # mgir:n4
        self.bn2 = nn.BatchNorm2d(out_ch)  # mgir:n5
        self.proj = (  # mgir:n6
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, padding=0, bias=False)
            if use_proj
            else nn.Identity()
        )
        self.proj_bn = nn.BatchNorm2d(out_ch) if use_proj else nn.Identity()  # mgir:n7
        self.relu2 = nn.ReLU()  # mgir:n9

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv1 = self.conv1(x)
        bn1 = self.bn1(conv1)
        relu1 = self.relu1(bn1)
        conv2 = self.conv2(relu1)
        bn2 = self.bn2(conv2)
        proj = self.proj(x)
        proj_bn = self.proj_bn(proj)
        add = bn2 + proj_bn  # mgir:n8  [B, out_ch, H', W']
        relu2 = self.relu2(add)
        return relu2
```

```python
# components/stage.py
from __future__ import annotations

import torch
from torch import nn

from .basic_block import BasicBlock


class Stage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block1 = BasicBlock(in_ch=in_ch, out_ch=out_ch, stride=2)  # mgir:s1
        self.block2 = BasicBlock(in_ch=out_ch, out_ch=out_ch, stride=1)  # mgir:s2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        block1 = self.block1(x)
        block2 = self.block2(block1)
        return block2
```

The `enabled_if` condition becomes a local `use_proj` because both disabled nodes share the same expression (common sub-expression hoisting is a deterministic codegen pass). Note `relu1` and `relu2` are separate members because they are separate nodes; the generator does not merge nodes behind the user's back.

### 5.2 Transformer block and TinyGPT (`tiny_gpt`, [d09](d09-graph-ir.md) §5.2)

```python
# components/core/attention.py  (source template shipped with mgir-core, copied verbatim)
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using scaled_dot_product_attention.

    x: [B, T, d_model] -> [B, T, d_model]
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).split(c, dim=-1)
        q = q.view(b, t, self.n_heads, c // self.n_heads).transpose(1, 2)  # [B, h, T, c/h]
        k = k.view(b, t, self.n_heads, c // self.n_heads).transpose(1, 2)
        v = v.view(b, t, self.n_heads, c // self.n_heads).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(y)
```

```python
# components/transformer_block.py
from __future__ import annotations

import torch
from torch import nn

from .core.attention import CausalSelfAttention


class TransformerBlock(nn.Module):
    """Pre-LayerNorm decoder block with causal self-attention.

    x: [B, T, d_model] -> y: [B, T, d_model]
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)  # mgir:t1
        self.attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)  # mgir:t2
        self.ln2 = nn.LayerNorm(d_model)  # mgir:t4
        self.ff1 = nn.Linear(d_model, d_ff)  # mgir:t5
        self.act = nn.GELU()  # mgir:t6
        self.ff2 = nn.Linear(d_ff, d_model)  # mgir:t7
        self.drop = nn.Dropout(dropout)  # mgir:t8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ln1 = self.ln1(x)
        attn = self.attn(ln1)
        add1 = x + attn  # mgir:t3
        ln2 = self.ln2(add1)
        ff1 = self.ff1(ln2)
        act = self.act(ff1)
        ff2 = self.ff2(act)
        drop = self.drop(ff2)
        add2 = add1 + drop  # mgir:t9
        return add2
```

```python
# model.py
from __future__ import annotations

import torch
from torch import nn

from .components.transformer_block import TransformerBlock


class TinyGPT(nn.Module):
    """tokens: int64 [B, T] (T <= max_len) -> logits: [B, T, vocab_size]"""

    def __init__(
        self,
        vocab_size: int = 8192,
        max_len: int = 256,
        d_model: int = 256,
        n_heads: int = 4,
        d_ff: int = 1024,
        n_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)  # mgir:g1
        self.pos_emb = nn.Embedding(max_len, d_model)  # mgir:g3
        self.blocks = nn.ModuleList(  # mgir:g5
            [
                TransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)  # mgir:g6
        self.head = nn.Linear(d_model, vocab_size, bias=False)  # mgir:g7
        self.head.weight = self.tok_emb.weight  # mgir:tie head.weight <- tok_emb.weight

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tok_emb = self.tok_emb(tokens)
        positions = torch.arange(tokens.shape[1], device=tokens.device)  # mgir:g2
        pos_emb = self.pos_emb(positions)
        add = tok_emb + pos_emb  # mgir:g4  [B, T, C] + [T, C]
        blocks = add
        for block in self.blocks:
            blocks = block(blocks)
        ln_f = self.ln_f(blocks)
        head = self.head(ln_f)
        return head


def build_model(**overrides) -> TinyGPT:
    return TinyGPT(**overrides)
```

Comments of the form `# mgir:<uid>` appear only on statements whose node cannot be recovered from the naming rule alone (members are matched by attribute name first) and on all member lines, which is where renames happen. Shape comments are generated from the validator's symbolic types and are informational; the parser ignores them. The `T <= max_len` constraint is documented in the docstring; an optional `torch._check(tokens.shape[1] <= self.max_len)` can be emitted when the export target is `torch.export`, which understands it as a shape guard.

## 6. Bidirectional synchronisation

### 6.1 Alternatives

| Strategy | How it works | Pros | Cons |
|---|---|---|---|
| **A. One-way generation only** | Graph → code; code is read-only output | Simple, always consistent | Violates "visual and code equally important"; experts leave the tool after export |
| **B. Round-trip with protected regions** | Generated code with `# BEGIN USER CODE` / `# END` markers; user edits only inside regions | Familiar (Qt Designer, old ORMs); simple merge | Brittle when users edit outside regions; user regions are invisible to the graph |
| **C. Restricted-subset parsing (libcst)** | Parse code back into MGIR when it uses only constructs the generator emits (plus a few more) | Real two-way editing of structure and params; precise; keeps comments | Only works for the subset; needs careful diffing to avoid churn |
| **D. Trace arbitrary modules (torch.fx / torch.export)** | Run the user's module symbolically; derive a graph | Works for most real PyTorch, including code written outside the platform | Produces graphs of *executions* (loops unrolled, Python logic evaluated at trace time); loses source structure; fails on data-dependent control flow |
| **E. Graph as source of truth + code ejection** | Users "eject" a definition to code; it becomes a custom node forever | Clear ownership; no sync problem | Ejected parts lose visual editing and shape checks |

### 6.2 Recommendation

A **layered combination**, with one rule about ownership:

1. **The graph is the source of truth** for visual packages. Generated code is a *view* with an edit affordance, not a second source.
2. **Code edits are parsed back with libcst (C)** when they stay within the supported subset (section 6.3). The result is a set of graph ops, shown as a diff in the editor and applied on acceptance.
3. **Edits outside the subset are not rejected**: the smallest enclosing region that is not representable becomes a **custom-code node** (E applied locally, automatically), with its port signature derived from variable liveness and its types from the dry-run. The user sees exactly which nodes became opaque and why.
4. **Code written elsewhere** (an existing `nn.Module` from a repo, a timm/HF model) enters through **import (D)**: torch.fx first, `torch.export` as fallback, untraceable parts as `external` or `custom` nodes (section 8).
5. **Code-first projects** are allowed: a package can be marked `source: code`, in which case the Python files are the source of truth, the graph is a derived, read-only visualisation refreshed by import, and the validator still runs on it. Switching a package from code-first to graph-first is an explicit one-time conversion.

Protected regions (B) are not used: they break as soon as users treat the file as normal Python, and the custom-node mechanism covers the same need with better visibility.

### 6.3 The supported subset

A class is round-trippable if it matches this shape (formally: a libcst matcher set, versioned with the generator):

```text
class <Name>(nn.Module):
    """docstring"""                                   # optional, kept as definition doc
    def __init__(self, <params with literal defaults and int/float/bool/str/tuple hints>) -> None:
        super().__init__()
        <local> = <param expression>                  # only pure expressions over params
        self.<id> = <ComponentCtor>(<args>)           # ctor known to the registry or a definition class
        self.<id> = <ComponentCtor>(...) if <param cond> else nn.Identity()
        self.<id> = nn.ModuleList([<Def>(...) for _ in range(<param expr>)])
        self.<a>.<param> = self.<b>.<param>           # tie
    def forward(self, <inputs with optional Optional[...] = None>) -> <type>:
        <name> = self.<id>(<names>)                   # module call
        <name> = <name> <op> <name>                   # + - * / @ on tensors
        <name> = torch.<fn>(<names or literal list>, <literal kwargs>)   # registered functions
        <name> = F.<fn>(...)                          # registered functional ops
        <name> = <name>.<method>(<literal args>)      # registered tensor methods (view, reshape,
                                                      #   permute, transpose, flatten, split, chunk)
        <a>, <b> = <expr returning tuple>
        <name> = <name>[<literal index/slice>]
        for <v> in self.<modulelist>: <acc> = <v>(<acc>)   # Repeat
        return <name> | (<names>,)
```

Argument values may be literals, constructor parameters, or arithmetic over them (becoming `=` expressions in MGIR). Shapes such as `x.shape[1]` are allowed as arguments to registered ops (`torch.arange(tokens.shape[1], device=tokens.device)` maps to `arange_like(dim=1)` through a registered pattern).

Everything else is outside the subset: `if`/`while` in `forward`, list comprehensions over tensors, `.item()`, calls to unregistered helpers, closures, attribute mutation in `forward`, `*args`, decorators, global state.

### 6.4 Parse-back algorithm

```python
import libcst as cst
import libcst.matchers as m

def parse_definition(cls: cst.ClassDef, registry, base: Definition) -> tuple[Definition, list[Diagnostic]]:
    init, fwd = find_method(cls, "__init__"), find_method(cls, "forward")
    params = params_from_signature(init)                      # names, defaults, hints
    members = {}                                              # attr name -> (component, args, uid?)
    for stmt in body_statements(init):
        if is_member_assignment(stmt):                        # self.<id> = Ctor(...)
            attr, ctor, args = unpack_member(stmt)
            comp = registry.resolve_ctor(ctor)                # nn.Conv2d -> core.nn.Conv2d@1
            members[attr] = MemberSpec(comp, args_to_params(comp, args), uid_from_comment(stmt))
        elif is_tie(stmt) or is_param_local(stmt) or m.matches(stmt, SUPER_INIT):
            ...
        else:
            return None, [unsupported(stmt, "__init__")]      # whole class becomes a custom node

    nodes, edges, regions = [], [], []
    env = {p: f"$in:{p}" for p in forward_inputs(fwd)}        # variable -> producing port
    pending: list[cst.BaseStatement] = []                     # current unsupported region
    for stmt in body_statements(fwd):
        lowered = match_supported(stmt, members, registry, env)
        if lowered is None:
            pending.append(stmt)
            continue
        if pending:
            regions.append(close_region(pending, env, later=[stmt]))   # -> custom node
            pending = []
        nodes += lowered.nodes; edges += lowered.edges; env.update(lowered.defs)
    ...
    return reconcile_ids(Definition(params=params, nodes=nodes, edges=edges), base), diagnostics
```

- **Custom regions** (`close_region`): inputs are the variables the region reads that were defined before it (liveness analysis over the straight-line body); outputs are variables it writes that are read later or returned. The region's source is extracted verbatim into a generated function `def <region_name>(self, a, b) -> tuple[...]` in `custom/<definition>_<n>.py`; any `self.<member>` it references stays a member of the definition and is passed through the node's `uses_members` list, so parameters are not duplicated.
- **Identity reconciliation** (`reconcile_ids`): match parsed members to base nodes by (1) `# mgir:<uid>` comment, (2) attribute name, (3) same component and same position in the topological order. Unmatched base nodes are deletions; unmatched parsed members are additions; a matched node with a different attribute name is a rename (uid preserved). This keeps layout, probes and diagnostics attached across edits.
- **Output**: a list of graph ops relative to the base revision (`set_param conv1.out_channels 256`, `add_node`, `connect`, `rename bn1 → norm1`), not a replacement graph. The editor shows them as a diff and applies them as one undoable transaction.

Example: the user edits `TransformerBlock.forward` by hand:

```python
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ln1 = self.ln1(x)
        attn = self.attn(ln1)
        if self.training and torch.rand(()) < 0.1:       # stochastic depth, hand-written
            attn = torch.zeros_like(attn)
        add1 = x + attn
        ...
```

Parse-back result: the `if` statement is outside the subset, so it becomes custom node `forward_region_1` with input `attn`, output `attn` (rebound), placed between `attn` and `add1`; the diff says "1 node added (custom code: stochastic depth branch, data-dependent control flow cannot be shown as a graph)". Static shape inference uses the declarative signature inferred from the region (output type = input type of `attn`, confirmed by dry-run).

### 6.5 Conflict handling

- **Soft lock per definition**: entering code edit mode on a definition makes it read-only on the canvas (and for collaborators). This avoids most conflicts by construction.
- **Three-way merge** when the graph moved anyway (another definition's change cascaded, a collaborator edited, or the user disabled the lock): base = revision the code was generated from; ours = current graph; theirs = ops parsed from code. Ops touching disjoint node uids merge automatically; ops on the same uid/param conflict and are shown side by side ("graph says `out_channels = 128`, code says `256`") with per-conflict choice.
- **Never rewrite user text silently**: after applying ops, the code view is regenerated; if regeneration would change lines the user did not touch (for example normalising a hand-written `nn.Conv2d(64, 128, 3)` to keyword form), the editor shows the normalisation diff once and the user can accept or keep the code-first mode.
- **Comments and blank lines** written by the user inside the supported subset are preserved where libcst can attach them to a statement that survives; comments inside custom regions are always preserved (verbatim source).

### 6.6 What cannot round-trip

Stated plainly, as the spec requires: arbitrary Python cannot always be represented visually. Data-dependent control flow, Python-level state, dynamic module creation in `forward`, metaprogramming, and calls into unregistered code have no faithful graph form. The platform's answer is that such code still runs and is still versioned, validated at its boundaries (declared or dry-run-inferred signatures) and exported unchanged; it is shown as an opaque custom node whose source is one click away.

### 6.7 Implementation status (2026-12-19)

`POST /model-studio/code-sync` is built with the standard library's `ast`, not libcst (ISS-0035 stays open; ISS-0178):

- `core/engines/model_studio/code_sync.py` reads the class codegen emitted for the definition: members from `__init__`
  (`self.<id> = ...`), dataflow from `forward`, one statement per node; `y = x` only renames a value.
- `core/engines/model_studio/code_match.py` renders each component's member and call templates with placeholder inputs and
  compares syntax trees: placeholders match any variable (that gives the edges), literals may differ (the parameter is
  found by keyword, value or position and takes the edited value), everything else must be identical. The new
  parameters are rendered again and must reproduce the edited code exactly, so a partial match never changes a node
  silently. The node's current component is tried first, then the library.
- A statement nothing reproduces (a loop, a functional call with no component, a member built from a class of the
  file) becomes a custom-code region: an `external` node (§8 note) wired to the graph values it reads, with
  `x-external.kind = "code"` and the source lines; the region is returned in `custom_nodes`.
- The result is the working copy with the changes (not saved), the GraphDiff-style changes and the validator report.
  409 when `base_content_hash` is not the working copy's hash; 422 for syntax errors or a changed `forward` signature.
- Code is parsed, never executed. Custom nodes lower to a module that raises, so the graph validates but cannot train
  until they are replaced. (Registered custom components are a different thing: they lower to their class, copied into
  model.py, and run under the custom-code policy, ISS-0123.)

## 7. Custom forward functions and custom modules

- **Custom module node**: a user class (`class GatedMix(nn.Module)`) in `custom/`, declared ports ([d09](d09-graph-ir.md) §8). Codegen imports it and calls it like any component.
- **Custom forward for a definition**: a definition can switch to `forward: custom`, keeping its members (still visible and configurable as nodes in a "members" view) but replacing the generated `forward` body with user code. This covers architectures whose wiring is logic rather than dataflow (early-exit networks, MoE dispatch) while still letting users configure layers visually. Validation then relies on the declared signature and the dry-run.
- **Custom functions** (`def swiglu(x, w1, w2)`) can be registered in the package as function components with declared signatures, giving users a lightweight path to new math ops without writing a module.

All custom code is executed only in the sandbox (dry-run, probes, training) ([d17](d17-security-and-isolation.md)); the API process only parses it with libcst.

**As built (ISS-0123):** a custom module node is a registered project component (`custom.<Name>@<version>`,
`core/engines/model_studio/custom_lowering.py`). Its class source is copied into `model.py` (not imported from a
`custom/` folder), so the file stays self-contained. The dry-run of such a graph runs in the custom component runner at
the `CUSTOM_CODE_ISOLATION` tier; training runs in the training process and is allowed only without authentication at
the process tier (ISS-0206 tracks the container trainer and serving under the policy).

## 8. Importing existing models

```mermaid
flowchart TD
  M[User module / HF / timm / torchvision] --> S{{Sandbox}}
  S --> T1[torch.fx symbolic_trace<br/>with registry-aware Tracer]
  T1 -- ok --> G1[Module-level graph]
  T1 -- submodule fails --> L[Mark submodule as leaf;<br/>retry; recurse into it separately]
  L --> G1
  G1 --> MAP[Map call_module / call_function<br/>to components]
  MAP --> O[Unmapped -> external node<br/>(importable class) or custom node (source)]
  S --> T2[Fallback: torch.export<br/>ATen graph + nn_module_stack]
  T2 --> RG[Regroup by module path]
  RG --> MAP
  O --> V[Dry-run at example sizes<br/>to capture port types]
  V --> P[MGIR package + weights binding]
```

**torch.fx first.** A custom `Tracer` treats every module whose class is in the component registry (`nn.Conv2d`, `nn.LayerNorm`, registered library blocks) as a leaf, so `call_module` nodes map one-to-one to components and node ids come from the module path (`layer1.0.conv1` → definition instance `layer1`, node `conv1`). Repeated identical child modules (same class, same constructor config, same internal graph) are folded into one definition with several instances, and `nn.ModuleList`/`nn.Sequential` loops into `Repeat` where the bodies are identical.

```python
import torch.fx as fx
from torch import nn

class RegistryTracer(fx.Tracer):
    def __init__(self, registry, opaque: set[str]):
        super().__init__()
        self.registry, self.opaque = registry, opaque

    def is_leaf_module(self, m: nn.Module, qualname: str) -> bool:
        return (
            self.registry.has_module(type(m))     # becomes a component node
            or qualname in self.opaque            # failed to trace before: external/custom node
            or super().is_leaf_module(m, qualname)
        )

def trace_with_fallback(model: nn.Module, registry) -> fx.GraphModule:
    opaque: set[str] = set()
    while True:
        try:
            graph = RegistryTracer(registry, opaque).trace(model)
            return fx.GraphModule(model, graph)
        except Exception as exc:                  # TraceError, data-dependent control flow, ...
            failing = locate_failing_submodule(model, exc, exclude=opaque)
            if failing is None:                   # the top-level forward itself is untraceable
                raise
            opaque.add(failing)                   # trace around it, then try it on its own
```

**torch.export fallback** for modules fx cannot handle but `torch.export` can (some dynamic-shape patterns): the ATen-level graph is regrouped using each node's `nn_module_stack` metadata into module-level nodes; modules whose ATen subgraph maps to a known component pattern become components, the rest become `external` nodes. This loses more structure, so it is the second choice.

**Hugging Face** models use `transformers.utils.fx.symbolic_trace` where the architecture supports it; otherwise each decoder layer becomes an `external` node (`transformers.models.<arch>.modeling_<arch>.<Layer>` with the config) and only the top-level wiring is visual. Models are constructed on the meta device from the config, so import never downloads or allocates weights; weights are bound separately.

**Weights binding**: because node ids follow module paths, the generated module's `state_dict()` keys equal the original's for fully visual imports. Imports record a `weights` binding (`artifact: hf://…` or an uploaded `safetensors`) plus a key map for any renamed paths. The importer verifies fidelity in the sandbox by loading the same weights into the original and the generated module and comparing outputs on random inputs (`torch.testing.assert_close`), and reports the result in the import dialog.

**Limits**: fx unrolls Python loops over non-`ModuleList` iterables and evaluates Python conditions at trace time, baking in one branch. The importer detects this (comparing traced graphs at two different example sizes, and checking for `torch.fx` warnings about control flow) and marks the affected module as `external` instead of emitting a silently specialised graph.

### 8.1 Implementation status (2026-12-19)

`core/engines/model_import/` (ISS-0175) imports torchvision, timm (when installed) and Hugging Face models:

- `builders` builds the model on the meta device: torchvision and timm by name, Hugging Face from `config.json`
  fetched through `PoliteHttpClient` (`hub`). A config with `auto_map` or an architecture transformers does not ship
  is refused (`trust_remote_code` code is never run here, whatever the request says).
- `tracer` runs the model once on meta tensors: forward hooks on *units* (a library layer, an attention block, a
  module that owns weights directly) and a `TorchFunctionMode` for tensor functions between them. `torch.fx` is not
  used: it cannot trace most Hugging Face forwards.
- `mapping` maps a unit to a component only when the component rebuilds it exactly (weights then bind by name);
  `graph` turns the trace into MGIR. Everything else becomes an opaque `core.external.Module{1..4}@1` node
  (`core/engines/model_studio/external.py`) carrying its weight count and recorded output shape (`-1` = B, `-2` = T), so
  shape inference continues after it.
- `analyse` sizes the graph with the validator and counts bindable weights; with a target graph its head is
  replaced. The analysis is stored for 24 h in `model_import_analyses`.
- The import job downloads the checkpoint (size cap, polite client), creates the graph (or a revision of the target)
  and writes the bound weights as safetensors next to the graph (`imports/<job>.safetensors`); a torch checkpoint is
  read with `weights_only=True`. Gaps: no Python-file source, no pause/stop of the job, only `model.safetensors` on
  the Hub (ISS-0181).
- **Model-family mappings (D1, ISS-0596).** `model_import/families.py` expands an attention, embedding, norm or
  activation module of BERT, GPT-2, Llama, T5, ViT (transformers) and timm's ViT into component nodes, matched by exact
  class name. A binding is `[key, shape, options]`; the options `join` (separate query, key and value projections into
  the packed one), `transpose` (GPT-2's `Conv1D`) and `also` (other names of a tied weight) are applied when weights are
  copied. Settings the components do not reproduce (scaled RoPE, per-layer attention scaling) keep the library module.
  A head tied to an embedding node becomes `shares`. Still library modules: BERT's embeddings (token types) and masked-LM
  head, and T5's encoder and decoder stacks (relative position bias shared between blocks); a weight tied across two
  library modules binds in both but is then trained separately.
- **Library-backed nodes (D2, ISS-0595).** While a model is built, `model_import/library.recording_constructors`
  wraps the `__init__` of each loaded module class, so every module keeps its constructor arguments. An unmapped
  module whose class is in torch, torchvision, timm or transformers, whose arguments encode as stored values (plain
  values, configs `{"$config": path, "values"}`, classes, partials, dtypes, tuples) and whose call takes only graph
  tensors and plain values becomes a `core.library.Module{1..4}@1` node (`model_studio/library_nodes.py`:
  `class_path`, `init`, `call`, weight count, recorded output). Codegen builds it with `mgir_library(path, init)`,
  which imports the class after checking the allowlist again, and calls it as recorded (`mgir_first` takes the first
  tensor it returns). It computes exactly what the library computes, its weights bind by name and it trains. If a
  call takes a tensor computed outside the graph (a mask, a position table), or a second output is used, or a tensor
  function inside a module mixes such tensors in, the enclosing module is recorded as one unit instead (up to six
  rounds; `analyse.trace_graph`). The validator refuses class paths outside the allowlist and configs with
  `auto_map` / `trust_remote_code`. A deployed graph's image installs the host's version of each library its
  library nodes use (`deploy.library_packages`). Node parameters gained the kinds `text` and `json`.

## 9. Exporting a standalone project

```text
tiny_gpt/
├── pyproject.toml            # name, python>=3.10, torch pinned to the run image's version, extras for external nodes
├── README.md                 # how to install, train, export; which parts are custom code; sync rules
├── mgir/
│   ├── package.json          # the MGIR revision (source of truth if re-imported into the platform)
│   └── codemap.json          # uid -> file/line ranges (lets the platform re-attach edits)
├── configs/
│   ├── recipe.yaml           # training recipe (d13), resolved
│   └── run.yaml              # single-machine run spec: device, precision, batch
├── src/tiny_gpt/
│   ├── __init__.py           # exports build_model / SUBMODELS
│   ├── model.py
│   ├── components/
│   │   ├── __init__.py
│   │   ├── transformer_block.py
│   │   └── core/attention.py # library source templates
│   ├── custom/               # custom-code nodes, verbatim
│   ├── data.py               # dataset loading from the recipe's data bindings (local paths / HF datasets)
│   └── train.py              # plain PyTorch loop generated from the recipe
└── tests/
    └── test_model.py         # instantiation, shape test at example sizes, param count, one train step on CPU
```

`train.py` is generated from the recipe's training program ([d13](d13-training-execution.md)): for `builtin.supervised` it is a readable loop with optimizer, scheduler, AMP (`torch.autocast`), gradient accumulation and clipping, checkpointing and early stopping, with an optional `torchrun` DDP path. It has no dependency on the platform or Ray. Custom training programs are exported as their source. A sketch of the core of the generated loop:

```python
def train(cfg: Recipe) -> None:
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    model = build_model(**cfg.model_args).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.max_steps)
    loss_fn = nn.CrossEntropyLoss()
    loader = make_loader(cfg, split="train")
    Path("checkpoints").mkdir(exist_ok=True)
    model.train()
    step = 0
    while step < cfg.max_steps:
        for i, (tokens, targets) in enumerate(loader):
            tokens, targets = tokens.to(device), targets.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.bf16):
                logits = model(tokens)
                loss = loss_fn(logits.flatten(0, 1), targets.flatten()) / cfg.grad_accum
            loss.backward()
            if (i + 1) % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % cfg.ckpt_every == 0:
                    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step},
                               f"checkpoints/step_{step}.pt")
                if step >= cfg.max_steps:
                    break
```

**As implemented (2026-12-18).** `GET /api/v1/model-graphs/{id}/export[?revision=&task=&target_column=]` returns the zip synchronously (graphs are small), not through an async job and object storage. The Model Studio "Export" button calls it after saving. The code is in `core/engines/model_studio/export.py`, with the standalone files as `.tmpl` resources in `project_template/`. Differences from the layout above:

- The recipe is `configs/recipe.json` (no YAML dependency). It holds the platform trainer's settings (optimizer, schedule, clipping, early stopping, validation split, seed) and the example input and output shapes. Every key is also a `train.py` flag.
- `train.py` mirrors `core/engines/model_studio/trainer.py`: feature normalisation, AdamW/SGD, cosine/linear/constant schedule, early stopping, best `model.pt` with `spec.json`. It has no AMP, gradient accumulation or DDP yet.
- `data.py` reads tables and image folders like the platform does.
- An objective graph is exported as `objective.py` and used as the loss.
- Graphs the platform cannot train (for example token inputs) are exported without `train.py`/`data.py`, and the README says why.
- There is no `components/` split: `model.py` holds every class.

The test (`tests/model_studio/test_project_export.py`) extracts the zip, runs its own pytest and trains it in a subprocess with only the project's `src/` on the path.

**Re-import**: an exported project can be imported back. If `mgir/package.json` and `codemap.json` are present and the code still parses within the subset, the platform performs a normal parse-back against that base revision (full fidelity); otherwise it falls back to fx import.

**Other export targets** are derived from the generated module, not from MGIR directly: `torch.export` (`.pt2`), ONNX via `torch.onnx.export(..., dynamo=True)`, TorchScript only for legacy consumers. Dynamic dims map from MGIR symbols to `torch.export.Dim` with the declared ranges.

## 10. Tests of round-trip fidelity

| Test | Property |
|---|---|
| Golden files | `codegen(g)` for each template and fixture equals the checked-in expected output (catches unintended generator changes) |
| Determinism | `codegen(g)` run twice, in different processes and Python hash seeds, is byte-identical |
| Graph round trip | `canon(parse(codegen(g))) == canon(g)` for every fixture (canonical form excludes layout and doc formatting) |
| Code round trip | For code in the subset: `format(codegen(parse(code))) == format(code)` up to normalisation rules |
| Property-based | `hypothesis` strategies generate random valid graphs from the component registry (random params, random DAGs with residuals, Repeat, ties, enabled_if); both round trips must hold |
| Numerical equivalence | Generated module vs a reference (template's hand-written PyTorch, or the original imported model): same seed and state dict → `torch.testing.assert_close` on outputs and on one optimizer step |
| Parse-back stability | Applying "no-op" edits (whitespace, comments, reordering independent statements) yields zero graph ops |
| Import zoo | Nightly fx import of a fixed list of torchvision/timm/HF models: % visual nodes, fidelity check, time; regressions fail the build |
| Custom region extraction | Fixtures with unsupported constructs produce the expected custom nodes, with correct liveness-derived ports, and the resulting module computes the same outputs as the edited code |

These run in CI on CPU with meta-device and small concrete tensors.

## 11. API

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/model-graphs/{id}/revisions/{rev}/code` | Generated files + code map (cached by hash and generator version) |
| `POST /api/v1/model-graphs/{id}/code/parse` | Body: edited file(s) + base revision → proposed ops, custom regions, conflicts |
| `POST /api/v1/model-graphs/{id}/export` | Async job → zip of the standalone project in object storage |
| `POST /api/v1/model-graphs/import` | Source (Python file, pip package + class, HF id, timm/torchvision name) → async sandbox job → new package |

## 12. Difficulty classification

| Capability | Class | Notes |
|---|---|---|
| Deterministic codegen from MGIR with libcst + ruff | Straightforward | |
| Module hierarchy from definitions, Repeat, ties, enabled_if, multi-output | Straightforward | |
| Code map (uid → line ranges) and selection sync | Straightforward | libcst `PositionProvider` after formatting |
| Standalone project export with recipe-derived `train.py` and tests | Substantial engineering | Many recipe features to cover cleanly |
| Parse-back of the restricted subset with identity reconciliation and op diffs | Substantial engineering | |
| Unsupported regions → custom nodes via liveness analysis | Substantial engineering | Straight-line code is easy; regions inside loops/branches need care |
| Three-way merge of graph ops with conflict UI | Substantial engineering | |
| fx import with registry-aware leaves, fallback opaque nodes, weights binding and fidelity check | Substantial engineering | |
| Folding repeated submodules into definitions/Repeat on import | Substantial engineering | Graph isomorphism on small graphs, practical |
| torch.export import with regrouping by `nn_module_stack` | Substantial engineering | Fast-moving APIs |
| Detecting trace-time specialisation (baked-in branches) reliably | Research | Heuristics only; no general guarantee |
| Lossless visual representation of arbitrary Python | Research / not achievable in general | Explicitly out of scope; custom nodes instead |
| Converting a custom region back into graph nodes automatically when it later becomes representable (e.g. a hand-written attention matched to a library component) | Research | Pattern matching on code semantics |

## 13. Open questions

1. Should the subset include simple `if <param>:` blocks inside `forward` (static, parameter-only conditions), mapped to `enabled_if`? Lean: yes in v2, since it is common in hand-written code.
2. Do we offer a Lightning/Fabric flavour of `train.py` in export, or only plain PyTorch? Lean: plain PyTorch only; fewer dependencies, easier to read.
3. How should licence headers and attribution work when exported projects include plugin source templates with different licences ([d18](d18-api-and-plugins.md))?
