// Where the objects of the lineage strip open.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { fullLineagePath, stripLink } = await import('../src/components/lineage/stripLinks.js');

test('each object opens its own page, the object itself is not a link', () => {
  assert.equal(stripLink('data', { id: 'd1', uri: '/d/a.csv' }), '/datasets/d1');
  assert.equal(stripLink('graph', { id: 'mg_1' }), '/studio/models/mg_1');
  assert.equal(stripLink('run', { id: 'e1' }), '/dashboard?tab=runs&run=e1');
  assert.equal(stripLink('model', { id: 'house-prices', version: 2, uri: '/m/1' }), '/models/house-prices?version=2');
  assert.equal(stripLink('deployment', { id: 'dep1' }), '/deployments/dep1');
  assert.equal(stripLink('run', { id: 'e1', current: true }), null);
});

test('an unregistered model opens its lineage, a deleted graph opens nothing', () => {
  assert.equal(stripLink('model', { id: null, uri: '/m/1' }), '/lineage?uri=%2Fm%2F1');
  assert.equal(stripLink('graph', { id: null, uri: null }), null);
});

test('the full lineage is that of the object, or of the model when a run or deployment is shown', () => {
  const stages = [{ kind: 'data', items: [{ uri: '/d/a.csv' }] }, { kind: 'model', items: [{ uri: '/m/1' }] }];
  assert.equal(fullLineagePath(stages), '/lineage?uri=%2Fm%2F1');
  stages[0].items[0].current = true;
  assert.equal(fullLineagePath(stages), '/lineage?uri=%2Fd%2Fa.csv');
  assert.equal(fullLineagePath([]), null);
});
