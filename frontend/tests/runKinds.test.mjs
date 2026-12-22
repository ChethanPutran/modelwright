// The Runs screen's kind filter (data, training, evaluation, release, deployment, ...).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const k = await import('../src/pages/Runs/RunsView/runKinds.js');

const runs = [
  { execution_id: 'a', run_kinds: ['data'] },
  { execution_id: 'b', run_kinds: ['train', 'evaluate', 'deploy'] },
  { execution_id: 'c', run_kinds: ['release'] },
  { execution_id: 'd' },
];

test('the options are the kinds the runs have, in pipeline order, after All kinds', () => {
  assert.deepEqual(k.kindOptions(runs).map((o) => o.id), ['all', 'data', 'train', 'evaluate', 'release', 'deploy']);
  assert.deepEqual(k.kindOptions([]).map((o) => o.label), ['All kinds']);
});

test('a run is kept under every kind it has; All kinds and an unknown kind keep every run', () => {
  const keep = (kind) => runs.filter(k.hasKind(kind)).map((r) => r.execution_id);
  assert.deepEqual(keep('deploy'), ['b']);
  assert.deepEqual(keep('data'), ['a']);
  assert.deepEqual(keep('all'), ['a', 'b', 'c', 'd']);
  assert.deepEqual(keep('nonsense'), ['a', 'b', 'c', 'd']);
  assert.deepEqual(keep(null), ['a', 'b', 'c', 'd']);
});
