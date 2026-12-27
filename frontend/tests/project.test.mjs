// Projects as workspaces (ISS-0057): browser state is kept per project, and a first visit has no project chosen.
import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

const store = new Map();
const events = new EventTarget();
globalThis.window = {
  addEventListener: events.addEventListener.bind(events),
  removeEventListener: events.removeEventListener.bind(events),
  dispatchEvent: events.dispatchEvent.bind(events),
  localStorage: {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k),
  },
};

const {
  DEFAULT_PROJECT, getProjectId, isProjectChosen, newProjectPath, newProjectStart, notifyProjectsChanged, onProjectsChanged, projectStorageKey, setProjectId,
} = await import(
  '../src/services/project.js'
);

beforeEach(() => store.clear());

test('a first visit has no project chosen and works in default', () => {
  assert.equal(isProjectChosen(), false);
  assert.equal(getProjectId(), DEFAULT_PROJECT);
});

test('choosing a project marks it chosen, including the default one', () => {
  setProjectId('p_abc');
  assert.equal(isProjectChosen(), true);
  assert.equal(getProjectId(), 'p_abc');
  setProjectId(DEFAULT_PROJECT);
  assert.equal(isProjectChosen(), true);
  assert.equal(getProjectId(), DEFAULT_PROJECT);
});

test('storage keys are per project and default keeps the old keys', () => {
  assert.equal(projectStorageKey('builder.pipeline'), 'builder.pipeline');
  setProjectId('p_abc');
  assert.equal(projectStorageKey('builder.pipeline'), 'p.p_abc.builder.pipeline');
  assert.notEqual(projectStorageKey('pipelineHistory'), projectStorageKey('pipelineHistory', 'p_other'));
});

test('a rename or delete tells the other project lists on the page to load again', () => {
  let heard = 0;
  const stop = onProjectsChanged(() => { heard += 1; });
  notifyProjectsChanged();
  stop();
  notifyProjectsChanged();
  assert.equal(heard, 1);
});

test('a template of the gallery is carried to the New Project sheet, and the project opens on its pipeline', () => {
  const url = new URL(newProjectPath('image_classifier'), 'http://x');
  assert.equal(url.pathname, '/projects');
  assert.equal(url.searchParams.get('new'), '1');
  assert.equal(url.searchParams.get('pipeline_template'), 'image_classifier');
  const template = { path: '/dashboard?tab=builder' };
  assert.equal(newProjectStart({ id: 'p_1', pipeline_id: 'pl_1' }, template), '/pipelines/pl_1');
  assert.equal(newProjectStart({ id: 'p_1', pipeline_id: null }, template), template.path);
  assert.equal(newProjectStart({ id: 'p_1' }, null), undefined);
});
