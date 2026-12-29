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
  DEFAULT_PROJECT, followProjectLink, getProjectId, isProjectChosen, linkedProject, newProjectPath, newProjectStart, notifyProjectsChanged, onProjectsChanged, projectStorageKey, setProjectId,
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

// ISS-0680: a link from Doc Explainer opened in the project this browser had open, and the graph was "not found".
const fakeHistory = () => {
  const calls = [];
  return { calls, state: { idx: 3 }, replaceState: (state, title, url) => calls.push({ state, url }) };
};

test('a link that names its project opens in that project, whatever this browser had open', () => {
  setProjectId('p_other');
  const history = fakeHistory();
  const followed = followProjectLink({ pathname: '/studio/models/mg_1', search: '?project=default', hash: '' }, history);
  assert.equal(followed, true);
  assert.equal(getProjectId(), DEFAULT_PROJECT);
  assert.equal(isProjectChosen(), true);
  assert.deepEqual(history.calls, [{ state: { idx: 3 }, url: '/studio/models/mg_1' }]);
});

test('the project parameter leaves the address and the rest of it stays', () => {
  const history = fakeHistory();
  followProjectLink({ pathname: '/studio/models/mg_1', search: '?view=full&project=p_87&tab=2', hash: '#node' }, history);
  assert.equal(getProjectId(), 'p_87');
  assert.equal(history.calls[0].url, '/studio/models/mg_1?view=full&tab=2#node');
});

test('a link without a project changes nothing', () => {
  setProjectId('p_mine');
  const history = fakeHistory();
  for (const search of ['', '?view=full', '?project=', '?project=%20']) {
    assert.equal(followProjectLink({ pathname: '/studio/models/mg_1', search, hash: '' }, history), false);
  }
  assert.equal(getProjectId(), 'p_mine');
  assert.deepEqual(history.calls, []);
});

test('the project of a link is read from its query', () => {
  assert.equal(linkedProject('?project=p_1'), 'p_1');
  assert.equal(linkedProject('?a=1&project=%20p_2%20'), 'p_2');
  assert.equal(linkedProject('?a=1'), null);
});
