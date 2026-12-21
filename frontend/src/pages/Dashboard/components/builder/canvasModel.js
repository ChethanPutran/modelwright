// The pipeline canvas's model, shared by the builder's local pipeline and a saved pipeline (GET
// /pipelines/definitions/{id}): nodes with a position and their run state, edges with the sides they leave and enter
// by, and the status texts the Workspace design draws. Pure functions, no React.

import { stepOnly } from '../../../../utils/stageConfig.js';

// The design's node grid: 140 x 64 cards, 170 px apart across and 150 px down, the first at (16, 40).
export const NODE_W = 140;
export const NODE_H = 64;
const COL = 170;
const ROW = 150;
const ORIGIN = { x: 16, y: 40 };

/** A local builder stage's status as the canvas's run status. */
const LOCAL_STATUS = { pending: 'waiting', queued: 'queued', running: 'running', completed: 'completed', failed: 'failed', cancelled: 'stopped', stopped: 'stopped', paused: 'paused' };

/** Depth of each node in the graph (roots 0), for nodes without a saved position. */
export function nodeLevels(ids, edges) {
  const level = Object.fromEntries(ids.map((id) => [id, 0]));
  for (let pass = 0; pass < ids.length; pass += 1) {
    let changed = false;
    edges.forEach(({ source, target }) => {
      if (source in level && target in level && level[target] < level[source] + 1) {
        level[target] = level[source] + 1;
        changed = true;
      }
    });
    if (!changed) break;
  }
  return level;
}

/** Positions for nodes that have none: one column per level, rows in order. Saved positions are kept. */
export function placeNodes(nodes, edges) {
  const levels = nodeLevels(nodes.map((n) => n.id), edges);
  const rows = {};
  return nodes.map((n) => {
    if (n.position && Number.isFinite(n.position.x) && Number.isFinite(n.position.y)) return n;
    const level = levels[n.id] ?? 0;
    const row = rows[level] ?? 0;
    rows[level] = row + 1;
    return { ...n, position: { x: ORIGIN.x + level * COL, y: ORIGIN.y + row * ROW } };
  });
}

/** The sides an edge leaves its source and enters its target by: across a row, straight down a column, or down
 * then across (an elbow) to a node lower and to the right. */
export function edgeSides() {
  // Every line leaves the source card's output dot (right) and enters the target card's input dot (left).
  return { from: 'right', to: 'left' };
}

// Card sizes for the lines: a stage card, and an assistant draft card (160 wide). Lines meet the cards `mid` px below
// their top, where the connection dots are.
const SHAPES = { stage: { w: NODE_W, h: NODE_H, mid: 33 }, draft: { w: 160, h: 62, mid: 32 } };
// How far a line runs straight out of a dot before it turns, and how far below the lower card a detour runs.
const STUB = 16;
const DETOUR = 24;

/** The SVG path of a line from card `a` to card `b` (their top-left positions; `kind` 'stage' or 'draft'). It always
 * starts at `a`'s output dot (right edge) and ends at `b`'s input dot (left edge), turning only at right angles. */
export function edgePath(a, b, kind = 'stage') {
  const { w, h, mid } = SHAPES[kind] || SHAPES.stage;
  const ax = a.x + w;
  const ay = a.y + mid;
  const by = b.y + mid;
  if (b.x > ax) {
    if (ay === by) return `M${ax} ${ay} L${b.x} ${by}`;
    const mx = (ax + b.x) / 2;
    return `M${ax} ${ay} L${mx} ${ay} L${mx} ${by} L${b.x} ${by}`;
  }
  // The target is behind or under the source: out to the right, round below (or between) the cards, in from the left.
  const gapTop = Math.min(a.y, b.y) + h;
  const gapBottom = Math.max(a.y, b.y);
  const y = gapBottom - gapTop >= 2 * STUB ? (gapTop + gapBottom) / 2 : Math.max(a.y, b.y) + h + DETOUR;
  return `M${ax} ${ay} L${ax + STUB} ${ay} L${ax + STUB} ${y} L${b.x - STUB} ${y} L${b.x - STUB} ${by} L${b.x} ${by}`;
}

/** The path of an implied arrow (a step reads from a step no arrow joins to it): between dots like any line, but
 * across a row it dips below the cards in between. */
export function impliedPath(a, b, kind = 'stage') {
  if (a.y !== b.y) return edgePath(a, b, kind);
  const { w, h, mid } = SHAPES[kind] || SHAPES.stage;
  const ax = a.x + w;
  const y = a.y + h + DETOUR + 10;
  return `M${ax} ${a.y + mid} L${ax + STUB} ${a.y + mid} L${ax + STUB} ${y} L${b.x - STUB} ${y} L${b.x - STUB} ${b.y + mid} L${b.x} ${b.y + mid}`;
}

/** The canvas nodes of a builder pipeline (local stages). */
export function nodesFromStages(stages) {
  return stages.map((s) => ({
    id: s.id,
    type: s.type,
    name: s.name,
    summary: s.summary || null,
    settings: s.config || {},
    position: s.position || null,
    draft: Boolean(s.draft),
    run: s.status ? { status: LOCAL_STATUS[s.status] || 'waiting', progress: typeof s.progress === 'number' ? s.progress / 100 : null } : null,
    error: s.error || null,
  }));
}

/** The document a builder pipeline is saved as (POST /pipelines/definitions): its stages placed on the grid, and
 * `edges` (getPipelineEdges: one per upstream step a stage reads from, with the field when it reads one). */
export function documentFromStages(stages, edges) {
  const links = edges.map((e) => ({
    source: e.source,
    target: e.target,
    input: e.data?.fields?.length === 1 ? e.data.fields[0].fieldKey : null,
  }));
  const placed = placeNodes(stages.map((s) => ({ id: s.id, position: s.position || null })), links);
  return {
    nodes: stages.map((s, i) => ({
      id: s.id,
      type: s.type,
      name: s.name,
      summary: s.summary || null,
      settings: s.config || {},
      position: placed[i].position,
    })),
    edges: links,
  };
}

/** The canvas nodes of a saved pipeline, with its latest run drawn over them. */
export function nodesFromDefinition(definition) {
  const run = definition?.latest_run;
  return (definition?.document?.nodes || []).map((n) => ({
    id: n.id,
    type: n.type,
    name: n.name,
    summary: n.summary || null,
    settings: n.settings || {},
    position: n.position || null,
    draft: Boolean(n.draft),
    run: run?.nodes?.[n.id] || null,
    error: null,
  }));
}

const pct = (progress) => `${Math.round((progress || 0) * 100)}%`;

/** The line a running node shows under its name: "Epoch 19 / 30 · 64%", or the percentage. */
export function runningDetail(run) {
  if (run?.epoch != null && run?.epochs != null) return `Epoch ${run.epoch} / ${run.epochs} · ${pct(run.progress)}`;
  return pct(run?.progress);
}

/** A node's status line: { mark, text, tone } ('● Completed', '○ Waiting', the backend's label when it has one). */
export function statusLine(run) {
  const status = run?.status || 'waiting';
  const words = { waiting: 'Waiting', queued: 'Waiting', running: 'Running', paused: 'Paused', completed: 'Completed', failed: 'Failed', stopped: 'Stopped', skipped: 'Skipped' };
  const tone = { completed: 'success', running: 'info', paused: 'warning', failed: 'error', stopped: 'warning' }[status] || 'secondary';
  const hollow = status === 'waiting' || status === 'queued' || status === 'skipped';
  return { mark: hollow ? '○' : '●', text: run?.label || words[status] || status, tone };
}

/** The inspector's status line: "Running · epoch 19 of 30", or the status word. */
export function inspectorStatus(run) {
  const line = statusLine(run);
  if (run?.status === 'running' && run.epoch != null && run.epochs != null) {
    return { ...line, text: `${line.text} · epoch ${run.epoch} of ${run.epochs}` };
  }
  return line;
}

/** An edge is drawn active while its source runs and its target is the next step to start. */
export const edgeActive = (sourceRun, targetRun) => sourceRun?.status === 'running' && targetRun?.status === 'queued';

/** "06:12": minutes and seconds since the run started. */
export function elapsed(startedAt, now = Date.now()) {
  const t = Date.parse(startedAt);
  if (!Number.isFinite(t)) return '';
  const s = Math.max(0, Math.floor((now - t) / 1000));
  const mm = Math.floor(s / 60);
  return `${String(mm).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
}

/** "CPU 8 · RAM 12 GB · GPU none". */
export function resourcesText(r) {
  if (!r) return '';
  return `CPU ${r.cpus} · RAM ${r.ram_gb} GB · GPU ${r.gpus ? r.gpus : 'none'}`;
}

/** A number setting as the inspector shows it: small values in exponent form (3e-4). */
export function settingText(value) {
  if (typeof value === 'number' && value !== 0 && Math.abs(value) < 1e-3) return value.toExponential();
  return value == null ? '' : String(value);
}

/** Whether a catalog field applies to these settings (its showWhen: { otherKey: [values] }). */
export function fieldShown(field, settings) {
  return Object.entries(field?.showWhen || {}).every(([key, values]) => values.includes(settings?.[key]));
}

/** The fields the inspector shows for a stage, resolved against its catalog definition. */
export function inspectorFields(catalogDef, settings) {
  if (!catalogDef) return { title: null, controls: [], toggles: [] };
  const def = stepOnly(catalogDef);
  const all = [...(def.fields || []), ...(def.advancedFields || [])];
  const values = { ...Object.fromEntries(all.map((f) => [f.key, f.default])), ...settings };
  const spec = def.inspector;
  const picked = spec
    ? spec.fields.map((f) => ({ ...all.find((x) => x.key === f.key), label: f.label, as: f.as })).filter((f) => f.key)
    : (def.fields || []).filter((f) => f.type !== 'artifact').map((f) => ({ ...f, as: f.type === 'boolean' ? 'toggle' : 'control' }));
  // Any step can take its settings from a recipe (an advanced field of every stage): the inspector always offers it.
  const recipeFields = (def.advancedFields || [])
    .filter((f) => (f.key === 'recipe' || f.key === 'recipe_revision') && !picked.some((p) => p.key === f.key))
    .map((f) => ({ ...f, as: 'control' }));
  // Every step can be gated (run_if, an advanced field of every stage): the inspector shows it with the main settings.
  const taken = new Set([...picked, ...recipeFields].map((f) => f.key));
  const rest = (def.advancedFields || []).filter((f) => f.type !== 'artifact' && !taken.has(f.key));
  const gate = rest.filter((f) => f.key === 'run_if').map((f) => ({ ...f, as: 'control' }));
  const shown = [...picked, ...recipeFields, ...gate].filter((f) => fieldShown(f, values));
  // The other advanced settings (compute placement, stage options) go in a folded "Advanced" section.
  const advanced = rest
    .filter((f) => f.key !== 'run_if' && fieldShown(f, values))
    .map((f) => ({ ...f, as: f.type === 'boolean' || f.type === 'checkbox' ? 'toggle' : 'control' }));
  return {
    title: spec?.title || 'Settings',
    values,
    controls: shown.filter((f) => f.as !== 'toggle'),
    toggles: shown.filter((f) => f.as === 'toggle'),
    advanced,
  };
}

const ANCESTOR_REF = /^[^\s<>=!.]+$/;

/**
 * What a step's "Run only if" can read: the `conditionOutputs` of the catalog entries of the steps that run before it
 * (its ancestors through `edges`), as `{ value: '<step>.<path>', label, type }`. A step is named by its name when that
 * is one word and unique, else by its id (the backend accepts both).
 */
export function conditionChoices(nodeId, nodes, edges, defs) {
  const ancestors = []; // nearest first: the step a gate usually reads (an evaluation) is listed before older ones
  const queue = [nodeId];
  while (queue.length) {
    const id = queue.shift();
    (edges || []).forEach((e) => {
      if (e.target === id && e.source !== nodeId && !ancestors.includes(e.source)) {
        ancestors.push(e.source);
        queue.push(e.source);
      }
    });
  }
  const count = (name) => (nodes || []).filter((n) => n.name === name).length;
  return ancestors.map((id) => (nodes || []).find((n) => n.id === id)).filter(Boolean).flatMap((n) => {
    const def = (defs || []).find((d) => d.id === n.type);
    const ref = n.name && ANCESTOR_REF.test(n.name) && count(n.name) === 1 ? n.name : n.id;
    return (def?.conditionOutputs || []).map((o) => ({ value: `${ref}.${o.path}`, label: `${n.name || n.id}: ${o.label}`, type: o.type }));
  });
}

const HAS_OP = /(==|!=|<=|>=|<|>)/;

/** The candidates that match the part of `text` being written (after the last `separator`); none once it has an operator. */
export function suggestionMatches(text, candidates, separator, limit = 40) {
  const part = separator ? String(text ?? '').split(separator).pop() : String(text ?? '');
  const token = part.trim().toLowerCase();
  if (HAS_OP.test(part)) return [];
  return (candidates || [])
    .filter((c) => !token || c.value.toLowerCase().includes(token) || (c.label || '').toLowerCase().includes(token))
    .slice(0, limit);
}

/** `text` with the part being written replaced by `candidate` (a number gets ` >= ` to finish with a value). */
export function applySuggestion(text, candidate, separator) {
  const insert = candidate.type === 'number' ? `${candidate.value} >= ` : candidate.value;
  if (!separator) return insert;
  const parts = String(text ?? '').split(separator);
  parts[parts.length - 1] = `${parts.length > 1 ? ' ' : ''}${insert}`;
  return parts.join(separator);
}

// The assistant's draft steps in a snake: four to a row, every other row right to left (Assistant design).
const DRAFT = { cols: 4, x0: 20, y0: 60, dx: 195, dy: 170 };

/** Canvas nodes and edges of an assistant's draft proposal: steps not applied yet, in order, each joined to the next. */
export function draftCanvas(proposal) {
  if (!proposal || proposal.status === 'applied' || proposal.status === 'discarded') return { nodes: [], edges: [] };
  const problems = proposal.problems || [];
  const nodes = (proposal.steps || []).map((step, i) => {
    const row = Math.floor(i / DRAFT.cols);
    const col = i % DRAFT.cols;
    const n = problems.filter((p) => p.step_id === step.id).length;
    return {
      id: `draft:${step.id}`,
      kind: 'draft',
      name: step.name,
      summary: step.summary || '',
      role: step.role || 'transform',
      problem: n > 0,
      tag: n ? `Draft · ${n} problem${n > 1 ? 's' : ''}` : 'Draft · not applied',
      position: { x: DRAFT.x0 + DRAFT.dx * (row % 2 ? DRAFT.cols - 1 - col : col), y: DRAFT.y0 + DRAFT.dy * row },
    };
  });
  const edges = nodes.slice(1).map((n, i) => ({ source: nodes[i].id, target: n.id }));
  return { nodes, edges };
}
