// The guided project: moving through the story and the steps, continuing after a reload, and what a step waits for.
import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';
import { isOnPage, stageSettings, stepHref, stepState } from '../src/components/guide/guideSteps.js';

const kept = new Map();
globalThis.window = {
  localStorage: { getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, v), removeItem: (k) => kept.delete(k) },
};
const { readProgress, useGuideStore } = await import('../src/components/guide/guideStore.js');

const GUIDE = { story: [{}, {}], steps: [{ page: 'datasets' }, { page: 'studio', object: 'graph' }] };
const PROGRESS = { projectId: 'p1', graphId: 'mg_1', stages: {}, index: 0, paused: false };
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
  assert.equal(at('evaluation_added', [{ type: 'training' }], []).done, false);
  assert.equal(at('evaluation_added', [{ type: 'evaluation' }], []).done, true);
  assert.equal(at('run_started', [], []).done, false);
  assert.deepEqual(at('run_finished', [], [{ status: 'running' }]), { done: false, failed: false });
  assert.deepEqual(at('run_finished', [], [{ status: 'failed' }]), { done: false, failed: true });
  assert.deepEqual(at('run_finished', [], [{ status: 'running' }, { status: 'failed' }]), { done: false, failed: false });
  assert.equal(at('run_finished', [], [{ status: 'completed' }]).done, true);
});
