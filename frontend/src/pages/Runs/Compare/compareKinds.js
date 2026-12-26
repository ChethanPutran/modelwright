// Run kinds in the Compare screen: which kinds the runs have, the metrics a kind lines up (declared by its stages in
// the stage catalog: `compare`), and the step of a run that does that kind of work. Pure functions, no React.
import { KIND_LABELS } from '../RunsView/runKinds.js';

const ORDER = Object.keys(KIND_LABELS);

/** The kinds that have runs to compare ([{ id, label, count }], in pipeline order); a run counts once, as `compare_kind`. */
export const comparableKinds = (runs) => ORDER
  .map((id) => ({ id, label: KIND_LABELS[id], count: (runs || []).filter((r) => r.compare_kind === id).length }))
  .filter((k) => k.count > 0);

/** The metrics stages declare for a run kind, without repeats: [{ key, label, better: 'max'|'min', source: 'series'|'report' }]. */
export const metricsForKind = (stages, kind) => {
  const seen = new Map();
  (stages || []).filter((s) => s.compare?.kind === kind).forEach((s) => s.compare.metrics.forEach((m) => { if (!seen.has(m.key)) seen.set(m.key, m); }));
  return [...seen.values()];
};

/** The step of a run that does `kind` of work (the training step of a training run; `step_kinds` names each step's kind), else its last step. */
export const stepOfKind = (run, kind) => {
  const steps = run?.steps || [];
  return steps.find((s) => run?.step_kinds?.[s.node_id] === kind) || steps[steps.length - 1];
};

/** The Compare screen on an experiment. */
export const experimentPath = (id) => `/compare?experiment=${encodeURIComponent(id)}`;

/** What a saved comparison opens: its experiment, or its runs. */
export const savedPath = (c) => (c.experiment_id ? experimentPath(c.experiment_id) : comparePath(c.kind, c.run_ids));

/** The Compare screen on one kind, and on these runs when given. */
export const comparePath = (kind, runIds = []) => `/compare?kind=${encodeURIComponent(kind)}${runIds.length ? `&runs=${runIds.map(encodeURIComponent).join(',')}` : ''}`;
