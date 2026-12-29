// The product tour's states: moving through it, skipping sections, and what a phone shows.
import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';
import { currentStep, flattenSteps, pointsIntoSidebar, useTourStore } from '../src/components/tour/tourStore.js';
import { findControl, plainName } from '../src/components/tour/findControl.js';
import { keepOnScreen, placeCard } from '../src/components/tour/placeCard.js';

const TOUR = { steps: [{ target: 'project' }, { target: 'notifications' }, { target: 'help' }] };
const state = () => useTourStore.getState();

beforeEach(() => state().close());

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
  assert.deepEqual(flattenSteps(SECTIONED).map((s) => s.target), ['data', 'datasets', 'labeling', 'bell', 'ship', 'models']);
  assert.deepEqual(flattenSteps(null), []);
});

test('a phone keeps the sidebar closed over a feature that shows its page', () => {
  state().open({ steps: [{ target: 'data', title: 'Data', page: 'datasets', features: [{ target: 'datasets', page: 'datasets' }, { target: 'help' }] }] }, true);
  state().next();
  const opens = [pointsIntoSidebar(state())];
  state().next();
  opens.push(pointsIntoSidebar(state()));
  state().next();
  opens.push(pointsIntoSidebar(state()));
  assert.deepEqual(opens, [true, false, true]);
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

const control = (name, { visible = true, label } = {}) => ({
  textContent: name,
  getAttribute: (a) => (a === 'aria-label' ? label ?? null : null),
  getClientRects: () => (visible ? [{}] : []),
});
const page = (...controls) => ({ querySelectorAll: () => controls });

test('controls are found by the name the user reads, the first visible name winning', () => {
  assert.equal(plainName('+ New  Component'), 'new component');
  assert.equal(plainName('Upload…'), 'upload');
  const run = control('Run');
  const hidden = control('Import…', { visible: false });
  const upload = control('Upload…');
  const icon = control('', { label: 'Share' });
  const pages = [page(control('Run Pipeline'), run), page(hidden, upload, icon)];
  assert.equal(findControl(['Run'], pages), run);
  assert.equal(findControl(['Import', 'Upload'], pages), upload);
  assert.equal(findControl(['Share'], pages), icon);
  assert.equal(findControl(['Missing'], pages), null);
  assert.equal(findControl([], pages), null);
});

test('the tooltip goes bottom right, or to the corner that covers no marked control', () => {
  const area = { left: 232, top: 0, width: 1208, height: 920 };
  const size = { width: 360, height: 260 };
  assert.deepEqual(placeCard(size, area, []), { left: 1064, top: 644 });
  assert.deepEqual(placeCard(size, area, [{ left: 1136, top: 647, width: 70, height: 28 }]), { left: 248, top: 644 });
  const phone = placeCard({ width: 366, height: 300 }, { left: 0, top: 0, width: 390, height: 780 }, []);
  assert.equal(phone.top, 464);
  assert.ok(phone.left >= 0);
});

test('a box that is moved stays wholly on the screen', () => {
  const [size, view] = [{ width: 360, height: 240 }, { width: 1440, height: 900 }];
  assert.deepEqual(keepOnScreen({ left: 500, top: 300 }, size, view), { left: 500, top: 300 });
  assert.deepEqual(keepOnScreen({ left: -50, top: 2000 }, size, view), { left: 8, top: 652 });
  assert.deepEqual(keepOnScreen({ left: 40, top: 40 }, { width: 366, height: 900 }, { width: 370, height: 800 }), { left: 0, top: 0 });
});
