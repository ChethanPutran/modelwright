// What the floating assistant sends about the open screen.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { pageContext, pagePath } = await import('../src/components/assistant/pageContext.js');

test('the screen is named by its address and title', () => {
  const context = pageContext({ pathname: '/runs/ab12/failure', search: '', title: 'Failed run' });
  assert.deepEqual(context, {
    kind: 'page', page: { path: '/runs/ab12/failure', title: 'Failed run' }, pipeline: null, graph_id: null, dataset_ids: null,
  });
  assert.equal(pageContext({ pathname: '/dashboard', search: '?tab=runs&run=ab12', title: 'Runs' }).page.path, '/dashboard?tab=runs&run=ab12');
});

test('sign-in answers and tokens in the address are not sent', () => {
  assert.equal(pagePath('/overview', '?code=x&state=y&token=z&tab=a'), '/overview?tab=a');
  assert.equal(pagePath('/overview', '?code=x'), '/overview');
});

test('a Model Studio graph and a canvas go along', () => {
  assert.equal(pageContext({ pathname: '/studio/models/g%201', title: 'x' }).graph_id, 'g 1');
  assert.equal(pageContext({ pathname: '/studio/models/new', title: 'x' }).graph_id, null);
  const pipeline = { name: 'p', nodes: [], edges: [] };
  assert.equal(pageContext({ pathname: '/pipelines/p1', title: 'p', pipeline }).pipeline, pipeline);
});

test('a title that is not text is left out', () => {
  assert.equal(pageContext({ pathname: '/overview', title: { node: true } }).page.title, '');
});
