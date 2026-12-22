// The Runs screen's kind filter: what kind of work a run's steps do, as GET /pipelines/executions lists it in each run's
// `run_kinds` (backend run_store.STEP_KINDS). A run that trains, evaluates and deploys has all three, so it is shown
// under each. Pure data and functions, so it can be tested without React.

export const KIND_LABELS = {
  data: 'Data',
  train: 'Training',
  evaluate: 'Evaluation',
  optimize: 'Optimization',
  release: 'Release',
  deploy: 'Deployment',
  inference: 'Batch inference',
  other: 'Other',
};
const ORDER = Object.keys(KIND_LABELS);

/** The kinds the runs have, in pipeline order, as filter options after 'All kinds'. */
export const kindOptions = (runs) => {
  const present = new Set((runs || []).flatMap((r) => r.run_kinds || []));
  return [{ id: 'all', label: 'All kinds' }, ...ORDER.filter((k) => present.has(k)).map((k) => ({ id: k, label: KIND_LABELS[k] }))];
};

/** Whether a run belongs under the chosen kind ('all', or a kind none of the runs has, keeps every run). */
export const hasKind = (kind) => (run) => !kind || kind === 'all' || !KIND_LABELS[kind] || (run.run_kinds || []).includes(kind);
