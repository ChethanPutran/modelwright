// The product tour's states: moving through it, skipping sections, and what a phone shows.
import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';
import { currentStep, pointsIntoSidebar, useTourStore, visibleSteps } from '../src/components/tour/tourStore.js';

const TOUR = { steps: [{ target: 'project' }, { target: 'notifications', requires_project: true }, { target: 'help' }] };
const state = () => useTourStore.getState();

beforeEach(() => state().close());

test('steps that need a project are left out until one is open', () => {
  assert.deepEqual(visibleSteps(TOUR, false).map((s) => s.target), ['project', 'help']);
  assert.equal(visibleSteps(TOUR, true).length, 3);
  assert.deepEqual(visibleSteps(null, true), []);
});

test('welcome, every step forward and back, then the completion screen', () => {
  state().open(TOUR, true);
  assert.equal(state().phase, 'welcome');
  assert.equal(currentStep(state()), null);
  state().next();
  state().previous(); // already at the first step
  assert.equal(currentStep(state()).target, 'project');
  state().next();
  assert.equal(currentStep(state()).target, 'notifications');
  state().previous();
  assert.equal(currentStep(state()).target, 'project');
  state().next();
  state().next();
  assert.equal(currentStep(state()).target, 'help');
  state().next();
  assert.equal(state().phase, 'finish');
  state().close();
  assert.equal(state().phase, 'closed');
});

test('opening does not restart a running tour, but starts a closed one from the beginning', () => {
  state().open(TOUR, true);
  state().next();
  state().next();
  state().open(TOUR, true);
  assert.equal(state().index, 1);
  state().close();
  state().open(TOUR, true);
  assert.deepEqual([state().phase, state().index], ['welcome', 0]);
});

test('a tour without steps does not open', () => {
  state().open({ steps: [] }, true);
  assert.equal(state().phase, 'closed');
});

test('a phone opens the sidebar only for the steps that point into it', () => {
  state().open(TOUR, true);
  assert.equal(pointsIntoSidebar(state()), false);
  state().next();
  assert.equal(pointsIntoSidebar(state()), true);
  state().next();
  assert.equal(pointsIntoSidebar(state()), false);
});

const SECTIONED = {
  steps: [
    { target: 'data', title: 'Data', features: [{ target: 'datasets' }, { target: 'labeling' }] },
    { target: 'bell', title: 'Bell', features: [] },
    { target: 'ship', title: 'Ship', features: [{ target: 'models' }] },
  ],
};
const shown = () => currentStep(state())?.target;

test('a section is followed by its features', () => {
  assert.deepEqual(visibleSteps(SECTIONED, true).map((s) => s.target), ['data', 'datasets', 'labeling', 'bell', 'ship', 'models']);
});

test('a section can be skipped from its first step or from inside it', () => {
  for (const stepsIntoIt of [0, 1, 2]) {
    state().open(SECTIONED, true);
    for (let i = 0; i <= stepsIntoIt; i += 1) state().next();
    state().skipSection();
    assert.equal(shown(), 'bell');
    state().close();
  }
});

test('skipping does nothing outside a section, and skipping the last section ends the tour', () => {
  state().open(SECTIONED, true);
  state().next();
  state().skipSection();
  state().skipSection();
  assert.equal(shown(), 'bell');
  state().next();
  state().skipSection();
  assert.equal(state().phase, 'finish');
});
