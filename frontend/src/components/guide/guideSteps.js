// What a guided step opens, fills in and waits for. Pure functions, tested without a browser.
import { PAGES, itemHref } from '../../navigation/sections.js';

// The project's graph is made with it; the other objects are what the user made in earlier steps (`progress.objects`).
const objectId = (name, progress) => (name === 'graph' ? progress.graphId : progress.objects?.[name]);

/** The address a step works on. */
export function stepHref(step, progress) {
  const page = PAGES.find((p) => p.id === step.page);
  if (!page) return null;
  const id = step.object && objectId(step.object, progress);
  return id ? `${page.path}/${encodeURIComponent(id)}` : itemHref(page);
}

// The page of whichever deployment is newest: any deployment's own page is it too.
const MONITORING = '/deployments/latest/monitoring';

/** Whether `location` is where the step works (a page below it counts, e.g. an opened report). */
export function isOnPage(href, location) {
  if (!href) return true;
  const [path, query] = href.split('?');
  const tab = new URLSearchParams(query).get('tab');
  const below = location.pathname === path || location.pathname.startsWith(`${path}/`)
    || (path === MONITORING && /^\/deployments\/[^/]+\/monitoring\/?$/.test(location.pathname));
  return below && (!tab || new URLSearchParams(location.search).get('tab') === tab);
}

/** `value` with every string that is a name in braces (`{recipe}`) replaced by what the user made under that name. */
export function fillIn(value, objects) {
  if (typeof value === 'string') {
    const name = /^\{(\w+)\}$/.exec(value)?.[1];
    return name && objects?.[name] !== undefined ? objects[name] : value;
  }
  if (Array.isArray(value)) return value.map((v) => fillIn(v, objects));
  if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, fillIn(v, objects)]));
  return value;
}

/**
 * The settings a stage's form opens with. A reference to another stage names its type (`@stage:training:model`), because
 * the user adds that stage; here it gets the id of the stage on the canvas.
 */
export function stageSettings(config, pipeline, objects = {}) {
  return Object.fromEntries(Object.entries(fillIn(config || {}, objects)).map(([key, value]) => {
    const ref = typeof value === 'string' ? /^@stage:([^:]+):(.+)$/.exec(value) : null;
    const stage = ref && pipeline.find((s) => s.type === ref[1]);
    if (!stage) return [key, value];
    return [key, `@stage:${stage.id}:${stage.config?.__output_names?.[ref[2]] || ref[2]}`];
  }));
}

/** Whether the user is where the step works. Run on a saved pipeline goes on, and is clicked again, on the scratch canvas. */
export function isAtStep(step, progress, location) {
  const runs = step.object === 'pipeline' && step.done_when?.endsWith('run_finished');
  return isOnPage(stepHref(step, progress), location)
    || (runs && isOnPage(stepHref({ page: 'scratch-canvas' }, progress), location));
}

/** The index of the first step after the chapter of `index`: where skipping an optional part leads. */
export function afterChapter(steps, index) {
  const next = steps.findIndex((s, i) => i > index && s.chapter !== steps[index].chapter);
  return next < 0 ? steps.length : next;
}

const LIVE = ['pending', 'queued', 'running', 'paused'];
const NUMERIC = /^u?(int|float)/i;
const WAITING = { done: false, failed: false };
const state = (done, found = undefined) => (done && found ? { done, failed: false, found } : { done: Boolean(done), failed: false });

// Done once one of `items` (newest first) succeeded; failed when none did and the newest is over.
const outcome = (items, succeeded, failed, found) => {
  const good = items.find(succeeded);
  if (good) return state(true, found?.(good));
  return { done: false, failed: Boolean(items[0]) && failed(items[0]) };
};
const runOutcome = (runs) => outcome(runs, (r) => r.status === 'completed', (r) => !LIVE.includes(r.status));

/** Whether a data pipeline has every step of the finished one, set up as far as that one is, and joined up. */
export function isDataPipelineReady(document, wanted) {
  const nodes = document?.nodes || [];
  const complete = wanted.nodes.every((w) => nodes.some((n) => n.step === w.step
    && Object.keys(w.settings).every((key) => ![undefined, null, ''].includes(n.settings?.[key]))));
  return complete && (document.edges || []).length >= wanted.edges.length;
}

/**
 * Whether the user has done what the step waits for: { done, failed, found }. `found` are the objects later steps open
 * or fill in. `facts` are what `loadFacts` looked up, lists newest first.
 */
export function stepState(doneWhen, facts, progress = {}, stage = null) {
  const objects = progress.objects || {};
  const { runs = [] } = facts;
  switch (doneWhen) {
    case 'featurize_added':
    case 'training_added':
    case 'evaluation_added':
      return state(facts.pipeline.some((s) => `${s.type}_added` === doneWhen));
    case 'stage_added': // the step's own stage, such as one a plugin adds
      return state(facts.pipeline.some((s) => s.type === stage));
    case 'run_started':
      return state(runs.length > 0);
    case 'run_finished':
      return runOutcome(runs);
    case 'rerun_finished':
      return runOutcome(runs.filter((r) => Date.parse(r.started_at) > Date.parse(facts.recipe?.updated_at)));
    case 'dataset_imported': {
      const [d] = facts.datasets;
      return state(d, d && { dataset: d.id, dataset_name: d.name });
    }
    case 'data_pipeline_created': {
      const [p] = facts.dataPipelines;
      return state(p, p && { data_pipeline: p.id });
    }
    case 'data_pipeline_ready':
      return state(isDataPipelineReady(facts.dataPipeline?.document, progress.materials.data_pipeline));
    case 'dataset_built': {
      const built = facts.builtDataset;
      if (!built) return WAITING;
      const clean = built.columns.length > 1 && built.columns.every((c, i) => !c.missing && (NUMERIC.test(c.dtype) || i === built.columns.length - 1));
      return clean ? state(true, { clean_dataset: built.path, clean_dataset_name: built.name }) : { done: false, failed: true };
    }
    case 'recipe_created':
      return outcome(facts.recipes, (r) => r.model_graph_id && r.dataset_name === objects.clean_dataset_name, () => true, (r) => ({ recipe: r.id }));
    case 'recipe_set_up': {
      const { settings, revision } = facts.recipe || {};
      const ready = settings?.max_steps === 0 && settings.learning_rate !== undefined;
      // The first such revision is what the user improves later, also when they come back to this step after that.
      return state(ready, { recipe_revision: objects.recipe_revision ?? revision });
    }
    case 'recipe_improved':
      return state(facts.recipe?.revision > objects.recipe_revision);
    case 'pipeline_created': {
      const [p] = facts.pipelines;
      return state(p, p && { pipeline: p.id });
    }
    case 'sweep_started': {
      const [s] = facts.sweeps;
      return state(s, s && { sweep: s.id });
    }
    case 'sweep_finished':
      return outcome(facts.sweeps, (s) => s.best && !LIVE.includes(s.status), (s) => !LIVE.includes(s.status), (s) => ({ sweep: s.id }));
    case 'comparison_saved':
      return state(facts.comparisons.length);
    case 'model_registered':
      return outcome(facts.models, (m) => m.version_count > 0, () => true);
    case 'model_promoted':
      return state(facts.models.some((m) => m.production_version));
    case 'batch_finished':
      return outcome(facts.batchJobs, (j) => j.status === 'completed', (j) => !LIVE.includes(j.status));
    case 'deployment_healthy':
      return outcome(facts.deployments, (d) => d.status === 'healthy', (d) => d.status === 'failed', (d) => ({ deployment: d.deployment_id }));
    case 'request_answered':
      return state(facts.deployment?.last_try?.status_code < 400);
    case 'drift_measured':
      return state(facts.monitoring?.drift?.length);
    case 'automation_saved':
      return state(facts.automations.length);
    default:
      return { done: true, failed: false };
  }
}
