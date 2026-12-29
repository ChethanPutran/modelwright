// The sweep's trial table lists the best trial first, whichever way the objective goes (ISS-0665).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { byObjective } = await import('../src/pages/Sweeps/format.js');
const trials = [{ number: 1, objective_value: 3 }, { number: 2, objective_value: null }, { number: 3, objective_value: 1 }];
const order = (direction) => [...trials].sort(byObjective(direction)).map((t) => t.number);

test('lowest first when minimising, highest first when maximising, unscored last', () => {
  assert.deepEqual(order('minimize'), [3, 1, 2]);
  assert.deepEqual(order('maximize'), [1, 3, 2]);
});
