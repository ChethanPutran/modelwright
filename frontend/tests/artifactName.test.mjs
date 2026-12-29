// Artifacts in folders named by an id are named after what made them (ISS-0671).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { isUnnamed, makerNames, reportTitle, shortUri } = await import('../src/utils/artifactName.js');
const { lineageChain } = await import('../src/pages/Runs/Lineage/chain.js');
const MODEL = '/var/models/training/p_605cd8b49ed9/edd419d1-920e-4884-a8cf-b09d99e6ecaa';

test('an id folder is shortened, a real name is kept', () => {
  assert.ok(isUnnamed(MODEL) && !isUnnamed('/data/house_prices.csv'));
  assert.equal(shortUri(MODEL), 'edd419d1');
  assert.equal(shortUri('/data/house_prices.csv/'), 'house_prices.csv');
});

test('a report is titled by its model, never by the project folder', () => {
  assert.equal(reportTitle({ model_name: 'house-prices', model_version: 1, model_uri: MODEL }), 'house-prices v1');
  assert.equal(reportTitle({ model_name: null, model_uri: MODEL }), 'Unregistered model edd419d1');
});

test('the lineage names an id folder after the step and run that made it', () => {
  const graph = {
    nodes: [{ uri: MODEL, kind: 'model', label: 'edd419d1-920e-4884-a8cf-b09d99e6ecaa' }, { uri: '/d/a.csv', kind: 'data', label: 'a.csv' }],
    edges: [{ src: '/d/a.csv', dst: MODEL, execution_id: 'x', run_number: 7, step_name: 'Training' }],
  };
  const chain = lineageChain(graph, MODEL);
  assert.equal(chain.find((c) => c.selected).label, 'Training output · run #7');
  assert.ok(chain.some((c) => c.label === 'a.csv'));
});

test('an evaluated model is named after its training step, not the evaluation that passed it on', () => {
  const at = (step_name, run_number, started_at) => ({ uri: MODEL, step_name, run_number, started_at });
  assert.deepEqual(makerNames([at('Evaluate', 9, '2026-12-29T06'), at('Train', 7, '2026-12-29T05'), at('Evaluate', 7, '2026-12-29T05')]), { [MODEL]: 'Train · run #7' });
  assert.deepEqual(makerNames([{ uri: '/data/a.csv', step_name: 'Load', run_number: 1 }]), {});
});
