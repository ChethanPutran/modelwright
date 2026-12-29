// The builder's stages: every stage the backend lists is offered, a plugin's too (ISS-0656).
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { offeredStages } from '../src/constants/offeredStages.js';

const start = () => {};

test('a stage without calls of its own, such as a plugin\'s, is offered', () => {
  const stages = [{ id: 'training', name: 'Train' }, { id: 'simulate_physics', name: 'Simulate physics', plugin: true, produces: [{ kind: 'data' }] }];
  const offered = offeredStages(stages, { training: { startApi: start } });
  assert.deepEqual(offered.map((s) => s.id), ['training', 'simulate_physics']);
  assert.equal(offered[0].startApi, start);
  assert.deepEqual([offered[0].produces, offered[0].requires], [[], []]);
  assert.equal(offered[1].startApi, undefined); // the builder then registers no job for it
  assert.deepEqual(offered[1].produces, [{ kind: 'data' }]);
});
