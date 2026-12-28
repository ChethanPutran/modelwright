// What a guided step looks up to tell whether it is done: the canvas kept in this browser, and the project's own lists.
import { apiService } from '../../services/api.jsx';
import { readPersistentState } from '../../hooks/usePersistentState.js';

const RECENT_RUNS = 50; // a sweep's trials are runs too, and must not push the pipeline's own runs off the list

const get = (path, params) => apiService.request(path, { params });
const items = (data) => (Array.isArray(data) ? data : data?.items || []);
const newestFirst = (list, key) => [...list].sort((a, b) => Date.parse(b[key]) - Date.parse(a[key]));
const one = (path, id) => (id ? get(`${path}/${encodeURIComponent(id)}`) : null);

/** The stages of the pipeline the guide works on: the saved one the user made for it, else the unsaved canvas. */
export async function pipelineStages(objects) {
  if (!objects?.pipeline) return readPersistentState('builder.pipeline', [], Array.isArray);
  const { document } = await one('/pipelines/definitions', objects.pipeline);
  return document.nodes.map((n) => ({ id: n.id, type: n.type, config: n.settings || {} }));
}

const LOOKUPS = {
  pipeline: pipelineStages,
  runs: async ({ pipeline }) => ((await apiService.listExecutions(RECENT_RUNS))?.executions || [])
    .filter((r) => !pipeline || r.pipeline_id === pipeline),
  datasets: async () => items(await apiService.listDatasets()),
  // The newest dataset under another name than the imported one, with its columns.
  builtDataset: async ({ dataset_name: imported }) => {
    const built = items(await apiService.listDatasets()).find((d) => d.name !== imported);
    if (!built) return null;
    const { columns } = await get(`/datasets/${encodeURIComponent(built.id)}/columns`);
    return { path: built.path, name: built.name, columns };
  },
  dataPipelines: async () => newestFirst(items(await get('/data-pipelines')), 'updated_at'),
  dataPipeline: ({ data_pipeline: id }) => one('/data-pipelines', id),
  recipes: async () => newestFirst(items(await get('/recipes')), 'updated_at'),
  recipe: ({ recipe }) => one('/recipes', recipe),
  pipelines: async () => newestFirst(items(await get('/pipelines/definitions')), 'updated_at'),
  sweeps: async () => newestFirst(items(await get('/sweeps')), 'created_at'),
  comparisons: async () => items(await get('/comparisons')),
  models: async () => items(await get('/models')),
  batchJobs: async () => items(await get('/batch-inference/jobs')),
  deployments: async () => items(await get('/deployment/deployments')),
  deployment: ({ deployment }) => one('/deployment/deployments', deployment),
  monitoring: ({ deployment }) => (deployment ? get(`/deployment/deployments/${encodeURIComponent(deployment)}/metrics`, { window: '1h' }) : null),
  automations: async () => items(await get('/automations')),
};

const NEEDS = {
  featurize_added: ['pipeline'],
  training_added: ['pipeline'],
  evaluation_added: ['pipeline'],
  stage_added: ['pipeline'],
  run_started: ['runs'],
  run_finished: ['runs'],
  rerun_finished: ['runs', 'recipe'],
  dataset_imported: ['datasets'],
  data_pipeline_created: ['dataPipelines'],
  data_pipeline_ready: ['dataPipeline'],
  dataset_built: ['builtDataset'],
  recipe_created: ['recipes'],
  recipe_set_up: ['recipe'],
  recipe_improved: ['recipe'],
  pipeline_created: ['pipelines'],
  sweep_started: ['sweeps'],
  sweep_finished: ['sweeps'],
  comparison_saved: ['comparisons'],
  model_registered: ['models'],
  model_promoted: ['models'],
  batch_finished: ['batchJobs'],
  deployment_healthy: ['deployments'],
  request_answered: ['deployment'],
  drift_measured: ['monitoring'],
  automation_saved: ['automations'],
};

/** What `stepState` needs for a step that waits for `doneWhen`, by name. */
export async function loadFacts(doneWhen, objects = {}) {
  const names = NEEDS[doneWhen] || [];
  const values = await Promise.all(names.map((name) => LOOKUPS[name](objects)));
  return Object.fromEntries(names.map((name, i) => [name, values[i]]));
}
