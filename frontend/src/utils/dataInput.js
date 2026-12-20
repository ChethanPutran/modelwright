// Which data pipeline a stage's data comes from: its data input names an upstream step, and that step (or the ones
// it passes data through) is a Data pipeline step. The columns of what that pipeline writes are what a column
// setting (target, time) can choose from.

// `@stage:<id>:<output>` (utils/artifacts.js parseArtifact; not imported so this file runs without the stage catalog).
const parseArtifact = (value) => {
  const m = typeof value === 'string' ? /^@stage:([^:]+):(.+)$/.exec(value) : null;
  return m ? { stageId: m[1], outputName: m[2] } : null;
};
const DATA_INPUT_KEYS = ['dataset_path', 'dataset', 'input_path'];
// Steps that read a dataset and write one with the same columns.
const PASS_THROUGH = new Set(['featurize', 'preprocessing', 'data_processing']);

/** The `pipeline_id` of the Data pipeline step the data of `config` comes from, or null. `stages` is the builder's
 * pipeline (each `{ id, type, config }`). */
export function dataPipelineIdOf(stages, config) {
  const seen = new Set();
  let current = config;
  for (;;) {
    const key = DATA_INPUT_KEYS.find((k) => parseArtifact(current?.[k]));
    const ref = key ? parseArtifact(current[key]) : null;
    const upstream = ref && stages.find((s) => s.id === ref.stageId);
    if (!upstream || seen.has(upstream.id)) return null;
    if (upstream.type === 'data_pipeline') return upstream.config?.pipeline_id || null;
    if (!PASS_THROUGH.has(upstream.type)) return null;
    seen.add(upstream.id);
    current = upstream.config;
  }
}

const FIELD_OF_DATA = DATA_INPUT_KEYS;

/** The uploaded dataset (from GET /datasets) that the data input of `config` names by its path, or null. */
export function uploadedDatasetOf(datasets, config) {
  const path = FIELD_OF_DATA.map((k) => config?.[k]).find((v) => typeof v === 'string' && v && !v.startsWith('@stage:'));
  return (datasets || []).find((d) => d.path === path) || null;
}
