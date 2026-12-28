// The guided project: moving through the story and the steps, continuing after a reload, and what a step waits for.
import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';
import { afterChapter, fillIn, isAtStep, isOnPage, stageSettings, stepHref, stepState } from '../src/components/guide/guideSteps.js';

const kept = new Map();
globalThis.window = {
  localStorage: { getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, v), removeItem: (k) => kept.delete(k) },
};
const { readProgress, useGuideStore } = await import('../src/components/guide/guideStore.js');

const GUIDE = { story: [{}, {}], steps: [{ page: 'datasets' }, { page: 'studio', object: 'graph' }] };
const PROGRESS = { guideId: 'g', materials: {}, objects: {}, projectId: 'p1', graphId: 'mg_1', stages: {}, index: 0, paused: false };
const state = () => useGuideStore.getState();

beforeEach(() => { state().leave(); kept.clear(); });

test('leaving keeps the step to continue at, finishing clears it', () => {
  state().resume(GUIDE, PROGRESS);
  state().goTo(1);
  assert.equal(readProgress().index, 1);
  state().leave();
  assert.equal(state().phase, 'closed');
  assert.deepEqual([readProgress().index, readProgress().paused], [1, true]);
  state().resume(GUIDE, readProgress());
  assert.deepEqual([state().index, readProgress().paused], [1, false]);
  state().goTo(2);
  assert.equal(state().phase, 'finish');
  assert.equal(readProgress(), null);
});

test('the story stops at its last page and keeps nothing', () => {
  state().openStory(GUIDE);
  state().goTo(1);
  state().goTo(2);
  assert.deepEqual([state().phase, state().index], ['story', 1]);
  state().leave();
  assert.equal(readProgress(), null);
});

test('a damaged kept value is ignored', () => {
  kept.set('modelwright.guidedProject', '{"projectId": 3}');
  assert.equal(readProgress(), null);
});

test('a step opens its page, or the project\'s model on it', () => {
  assert.equal(stepHref(GUIDE.steps[1], PROGRESS), '/studio/models/mg_1');
  assert.equal(isOnPage('/evaluation', { pathname: '/evaluation/r1', search: '' }), true);
  assert.equal(isOnPage('/dashboard?tab=runs', { pathname: '/dashboard', search: '?tab=logs' }), false);
});

test('a reference to a stage type becomes the stage on the canvas, with the name its output has there', () => {
  const pipeline = [{ id: 'training-7', type: 'training', config: { __output_names: { model: 'finder' } } }];
  const config = { model_path: '@stage:training:model', dataset_path: '/d' };
  assert.deepEqual(stageSettings(config, pipeline), { model_path: '@stage:training-7:finder', dataset_path: '/d' });
});

test('steps wait for the stage, the run and its success', () => {
  const at = (doneWhen, pipeline, runs) => stepState(doneWhen, { pipeline, runs });
  assert.equal(at('featurize_added', [{ type: 'featurize' }], []).done, true);
  assert.equal(at('evaluation_added', [{ type: 'training' }], []).done, false);
  assert.equal(at('evaluation_added', [{ type: 'evaluation' }], []).done, true);
  assert.equal(at('run_started', [], []).done, false);
  assert.deepEqual(at('run_finished', [], [{ status: 'running' }]), { done: false, failed: false });
  assert.deepEqual(at('run_finished', [], [{ status: 'failed' }]), { done: false, failed: true });
  assert.deepEqual(at('run_finished', [], [{ status: 'running' }, { status: 'failed' }]), { done: false, failed: false });
  assert.equal(at('run_finished', [], [{ status: 'completed' }]).done, true);
});

test('a step can wait for any stage, such as one a plugin adds', () => {
  const pipeline = [{ type: 'record_episodes' }, { type: 'train_policy' }];
  assert.equal(stepState('stage_added', { pipeline }, {}, 'train_policy').done, true);
  assert.equal(stepState('stage_added', { pipeline }, {}, 'evaluate_policy').done, false);
  assert.equal(stepState('stage_added', { pipeline }, {}, null).done, false);
});

test('progress kept before there were several guides belongs to the first one', () => {
  kept.set('modelwright.guidedProject', JSON.stringify({ projectId: 'p1', graphId: 'mg_1', stages: {}, index: 3, paused: true }));
  assert.deepEqual([readProgress().guideId, readProgress().objects, readProgress().index], ['hidden_planets', {}, 3]);
});

test('what the user made is kept, opened by later steps and filled into forms', () => {
  state().openChoice([GUIDE]);
  assert.equal(state().phase, 'choose');
  state().resume(GUIDE, PROGRESS);
  state().remember({ recipe: 'rc_1' });
  assert.deepEqual(readProgress().objects, { recipe: 'rc_1' });
  assert.equal(stepHref({ page: 'recipes', object: 'recipe' }, state().progress), '/recipes/rc_1');
  assert.equal(stepHref({ page: 'recipes', object: 'recipe' }, PROGRESS), '/recipes');
  assert.deepEqual(fillIn({ recipe_id: '{recipe}', values: ['{later}', 5] }, { recipe: 'rc_1' }), { recipe_id: 'rc_1', values: ['{later}', 5] });
});

test('a run started from a saved pipeline goes on, on the scratch canvas', () => {
  const progress = { ...PROGRESS, objects: { pipeline: 'pl_1' } };
  const scratch = { pathname: '/dashboard', search: '?tab=builder' };
  assert.equal(isAtStep({ page: 'builder', object: 'pipeline', done_when: 'rerun_finished' }, progress, scratch), true);
  assert.equal(isAtStep({ page: 'builder', object: 'pipeline', done_when: 'training_added' }, progress, scratch), false);
});

test('skipping leads to the next chapter, or the end', () => {
  const steps = [{ chapter: 'A' }, { chapter: 'B' }, { chapter: 'B' }, { chapter: 'C' }];
  assert.deepEqual([afterChapter(steps, 1), afterChapter(steps, 3)], [3, 4]);
});

test('a cleaned dataset has numbers and no gaps, except for the last column', () => {
  const at = (...columns) => stepState('dataset_built', { builtDataset: { name: 'clean', path: '/c.csv', columns } });
  const depth = { dtype: 'float64', missing: 0 };
  const water = { dtype: 'object', missing: 0 };
  assert.deepEqual(at(depth, water).found, { clean_dataset: '/c.csv', clean_dataset_name: 'clean' });
  assert.equal(at({ ...depth, missing: 2 }, water).failed, true);
  assert.equal(at(water, depth, water).failed, true);
  assert.deepEqual(stepState('dataset_built', { builtDataset: null }), { done: false, failed: false });
});

test('a data pipeline is ready with every step set up and joined', () => {
  const nodes = [{ step: 'file', settings: { dataset_id: '{dataset}' } }, { step: 'dedupe', settings: {} }];
  const progress = { materials: { data_pipeline: { nodes, edges: [{}] } } };
  const at = (document) => stepState('data_pipeline_ready', { dataPipeline: { document } }, progress).done;
  assert.equal(at({ nodes: [{ step: 'dedupe' }, { step: 'file', settings: { dataset_id: 'd1' } }], edges: [{}] }), true);
  assert.equal(at({ nodes: [{ step: 'dedupe' }, { step: 'file', settings: {} }], edges: [{}] }), false);
  assert.equal(at({ nodes: [{ step: 'dedupe' }, { step: 'file', settings: { dataset_id: 'd1' } }], edges: [] }), false);
});

test('a recipe is improved after it was set up, and the pipeline has to run after that', () => {
  const settings = { max_steps: 0, learning_rate: 0.00005 };
  assert.equal(stepState('recipe_set_up', { recipe: { revision: 1, settings: {} } }).done, false);
  assert.deepEqual(stepState('recipe_set_up', { recipe: { revision: 2, settings } }).found, { recipe_revision: 2 });
  const progress = { objects: { recipe_revision: 2 } };
  assert.equal(stepState('recipe_improved', { recipe: { revision: 2, settings } }, progress).done, false);
  assert.equal(stepState('recipe_improved', { recipe: { revision: 3, settings } }, progress).done, true);
  const recipe = { updated_at: '2026-01-01T10:00:00Z' };
  const run = (started_at) => ({ status: 'completed', started_at });
  assert.equal(stepState('rerun_finished', { recipe, runs: [run('2026-01-01T09:00:00Z')] }).done, false);
  assert.equal(stepState('rerun_finished', { recipe, runs: [run('2026-01-01T11:00:00Z')] }).done, true);
});

test('a deployment counts once it is healthy, and an answer once it is not an error', () => {
  const at = (...deployments) => stepState('deployment_healthy', { deployments });
  assert.deepEqual(at({ status: 'healthy', deployment_id: 'd1' }).found, { deployment: 'd1' });
  assert.equal(at({ status: 'failed' }).failed, true);
  assert.deepEqual(at(), { done: false, failed: false });
  assert.equal(stepState('request_answered', { deployment: { last_try: null } }).done, false);
  assert.equal(stepState('request_answered', { deployment: { last_try: { status_code: 400 } } }).done, false);
  assert.equal(stepState('request_answered', { deployment: { last_try: { status_code: 200 } } }).done, true);
});
