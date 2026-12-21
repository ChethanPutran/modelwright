// Which data pipeline a stage's data comes from: its data input names an upstream step, and that step (or the ones
// it passes data through) is a Data pipeline step. The columns of what that pipeline writes are what a column
// setting (target, time) can choose from.

// `@stage:<id>:<output>` (utils/artifacts.js parseArtifact; not imported so this file runs without the stage catalog).
const parseArtifact = (value) => {
  const m = typeof value === 'string' ? /^@stage:([^:]+):(.+)$/.exec(value) : null;
  return m ? { stageId: m[1], outputName: m[2] } : null;
};
export const DATA_INPUT_KEYS = ['dataset_path', 'dataset', 'input_path'];
// Steps that read a dataset and write one with the same columns.
const PASS_THROUGH = new Set(['featurize', 'preprocessing', 'data_processing']);

/** Where the data of `config` comes from: `{ pipelineId }` (a Data pipeline step), `{ path }` (a dataset path typed in
 * or chosen), or null when that is not known before a run (web collection, a missing step, a loop). `stages` is the
 * builder's pipeline (each `{ id, type, config }`). A step whose data input is empty reads what the arrow into it
 * brings: `sourceOf(stepId)` names that step (the backend's wiring), starting from `stepId` for `config` itself. */
export function dataSourceOf(stages, config, { sourceOf = null, stepId = null } = {}) {
  const seen = new Set();
  let current = config;
  let currentId = stepId;
  for (;;) {
    const key = DATA_INPUT_KEYS.find((k) => current?.[k]);
    const value = key ? current[key] : null;
    const ref = parseArtifact(value);
    if (value && !ref) return { path: String(value) };
    const upstreamId = ref ? ref.stageId : sourceOf && currentId ? sourceOf(currentId) : null;
    const upstream = upstreamId && stages.find((s) => s.id === upstreamId);
    if (!upstream || seen.has(upstream.id)) return null;
    if (upstream.type === 'data_pipeline') return upstream.config?.pipeline_id ? { pipelineId: upstream.config.pipeline_id } : null;
    if (!PASS_THROUGH.has(upstream.type)) return null;
    seen.add(upstream.id);
    current = upstream.config;
    currentId = upstream.id;
  }
}

/** The `pipeline_id` of the Data pipeline step the data of `config` comes from, or null (references only). */
export function dataPipelineIdOf(stages, config) {
  const key = DATA_INPUT_KEYS.find((k) => parseArtifact(config?.[k]));
  return key ? dataSourceOf(stages, { [key]: config[key] })?.pipelineId || null : null;
}

const FIELD_OF_DATA = DATA_INPUT_KEYS;

/** The uploaded dataset (from GET /datasets) that the data input of `config` names by its path, or null. */
export function uploadedDatasetOf(datasets, config) {
  const path = FIELD_OF_DATA.map((k) => config?.[k]).find((v) => typeof v === 'string' && v && !v.startsWith('@stage:'));
  return (datasets || []).find((d) => d.path === path) || null;
}
