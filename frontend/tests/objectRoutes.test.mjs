// Where backend object references and page keys open in the app.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { emptyStatePath, objectPath, pagePath } = await import('../src/navigation/objectRoutes.js');

test('object references open their screen, unknown kinds open nothing', () => {
  assert.equal(objectPath({ kind: 'run', id: 'e1' }), '/dashboard?tab=runs&run=e1');
  assert.equal(objectPath({ kind: 'dataset', id: 'd1' }), '/datasets/d1');
  assert.equal(objectPath({ kind: 'pipeline', id: 'pl_1' }), '/pipelines/pl_1');
  assert.equal(objectPath({ kind: 'deployment', id: 'dep1' }), '/deployments/dep1');
  assert.equal(objectPath({ kind: 'project', id: 'p_1' }), '/overview');
  assert.equal(objectPath({ kind: 'model_version', id: 'retina:3' }), '/models/retina?version=3');
  assert.equal(objectPath({ kind: 'model_graph', id: 'mg 1' }), '/studio/models/mg%201');
  assert.equal(objectPath({ kind: 'secret', id: 'HF_TOKEN' }), '/secrets');
  assert.equal(objectPath({ kind: 'comment', id: 'c1' }), null);
  assert.equal(objectPath(null), null);
});

test('backend page keys map to routes', () => {
  assert.equal(pagePath('templates'), '/templates');
  assert.equal(pagePath('new_project'), '/projects?new=1');
  assert.equal(pagePath('nope'), null);
});

test('empty-state buttons open their screens, unknown targets open nothing', () => {
  assert.equal(emptyStatePath('pipeline_canvas'), '/dashboard?tab=builder');
  assert.equal(emptyStatePath('dataset_upload'), '/datasets?upload=1');
  assert.equal(emptyStatePath('data_sources'), '/data-sources');
  assert.equal(emptyStatePath('model_import'), '/studio/import');
  assert.equal(emptyStatePath('batch_inference'), '/batch-inference');
  assert.equal(emptyStatePath('somewhere'), null);
});

test('runLogsPath opens the Logs screen on one run', async () => {
  const { runLogsPath } = await import('../src/navigation/objectRoutes.js');
  assert.equal(runLogsPath('a b/1'), '/dashboard?tab=logs&run=a%20b%2F1');
  assert.equal(runLogsPath('r1', 'deploy step'), '/dashboard?tab=logs&run=r1&step=deploy%20step');
});
