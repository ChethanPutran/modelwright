// Where an object the backend names (an ObjectRef { kind, id, label }, d21) opens in the app, and where the page keys
// the backend uses (onboarding targets) lead. Pure data and functions, so it can be tested without React.

const enc = encodeURIComponent;

// The Logs screen opened on one run (follows it live while it runs), and on one of its steps when `step` is given (the
// Logs link of a deployment, an evaluation report or a model version opens the step that made it).
export const runLogsPath = (id, step = null) => `/dashboard?tab=logs&run=${enc(id)}${step ? `&step=${enc(step)}` : ''}`;

// The page of one machine (D28), by its machine id; a compute unit id ('lab-2/gpu0') opens its machine.
export const machinePath = (id) => `/compute/machines/${enc(String(id).split('/')[0])}`;

const OBJECT_ROUTES = {
  run: (id) => `/dashboard?tab=runs&run=${enc(id)}`,
  sweep: () => '/dashboard?tab=runs',
  dataset: (id) => `/datasets/${enc(id)}`,
  model_graph: (id) => `/studio/models/${enc(id)}`,
  pipeline: (id) => `/pipelines/${enc(id)}`,
  deployment: (id) => `/deployments/${enc(id)}`,
  project: () => '/overview',
  model_version: (id) => `/models/${enc(id.split(':')[0])}?version=${enc(id.split(':').pop())}`,
  artifact: () => '/dashboard?tab=artifacts',
  automation: () => '/automations',
  data_pipeline: (id) => `/data-pipelines/${enc(id)}`,
  data_generator: (id) => `/data-generators/${enc(id)}`,
  secret: () => '/secrets',
  machine: machinePath,
};

/** The app path that opens an ObjectRef, or null when the app has no screen for that kind yet. */
export function objectPath(ref) {
  const route = ref && OBJECT_ROUTES[ref.kind];
  return route ? route(ref.id) : null;
}

const PAGE_KEYS = {
  new_project: '/projects?new=1',
  data_sources: '/datasets',
  templates: '/templates',
};

/** The app path for a backend page key (e.g. an onboarding step's target), or null. */
export const pagePath = (key) => PAGE_KEYS[key] || null;

// The screens an empty state's buttons open (EmptyStateAction.target, d21 "EmptyStates").
const EMPTY_STATE_TARGETS = {
  pipeline_canvas: '/dashboard?tab=builder',
  templates: '/templates',
  dataset_upload: '/datasets?upload=1',
  data_sources: '/data-sources',
  model_import: '/studio/import',
  training_recipes: '/recipes',
  deployments: '/deployments',
  batch_inference: '/batch-inference',
};

/** The app path an empty state's button opens, or null for a target this frontend does not know yet. */
export const emptyStatePath = (target) => EMPTY_STATE_TARGETS[target] || null;
