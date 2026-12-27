// What a guided step opens, fills in and waits for. Pure functions, tested without a browser.
import { PAGES, itemHref } from '../../navigation/sections.js';

/** The address a step works on. */
export function stepHref(step, progress) {
  const page = PAGES.find((p) => p.id === step.page);
  if (!page) return null;
  return step.object === 'graph' ? `${page.path}/${encodeURIComponent(progress.graphId)}` : itemHref(page);
}

/** Whether `location` is where the step works (a page below it counts, e.g. an opened report). */
export function isOnPage(href, location) {
  if (!href) return true;
  const [path, query] = href.split('?');
  const tab = new URLSearchParams(query).get('tab');
  const below = location.pathname === path || location.pathname.startsWith(`${path}/`);
  return below && (!tab || new URLSearchParams(location.search).get('tab') === tab);
}

/**
 * The settings a stage's form opens with. A reference to another stage names its type (`@stage:training:model`), because
 * the user adds that stage; here it gets the id of the stage on the canvas.
 */
export function stageSettings(config, pipeline) {
  return Object.fromEntries(Object.entries(config || {}).map(([key, value]) => {
    const ref = typeof value === 'string' ? /^@stage:([^:]+):(.+)$/.exec(value) : null;
    const stage = ref && pipeline.find((s) => s.type === ref[1]);
    if (!stage) return [key, value];
    return [key, `@stage:${stage.id}:${stage.config?.__output_names?.[ref[2]] || ref[2]}`];
  }));
}

const LIVE = ['pending', 'queued', 'running', 'paused'];

/** Whether the user has done what the step waits for: { done, failed }. `runs` are the project's, newest first. */
export function stepState(doneWhen, { pipeline, runs }) {
  const [latest] = runs;
  switch (doneWhen) {
    case 'training_added':
    case 'evaluation_added':
      return { done: pipeline.some((s) => `${s.type}_added` === doneWhen), failed: false };
    case 'run_started':
      return { done: runs.length > 0, failed: false };
    case 'run_finished':
      return {
        done: runs.some((r) => r.status === 'completed'),
        failed: Boolean(latest) && !LIVE.includes(latest.status) && !runs.some((r) => r.status === 'completed'),
      };
    default:
      return { done: true, failed: false };
  }
}
