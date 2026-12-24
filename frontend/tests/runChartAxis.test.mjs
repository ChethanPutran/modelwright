// The run chart's x axis: from 0, wide enough for the run, named after what the points count.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { xAxis } = await import('../src/pages/Runs/RunsView/runChartAxis.js');

test('a short graph run keeps the design scale, starts at 0 and counts epochs', () => {
  const a = xAxis(12, 30, 43.3);
  assert.equal(a.xMax, 43.3);
  assert.equal(a.ticks[0].value, 0);
  assert.deepEqual(a.ticks.map((t) => t.value), [0, 10, 20, 30]);
  assert.equal(a.unit, 'epoch');
});

test('a language-model run reported every 10 steps is drawn whole, by step, from 0', () => {
  const a = xAxis(1200, 3, 43.3);
  assert.ok(a.xMax >= 1200);
  assert.equal(a.ticks[0].value, 0);
  assert.ok(a.ticks.length >= 3 && a.ticks.length <= 6);
  assert.equal(a.unit, 'step');
  assert.equal(xAxis(500, null, 43.3).unit, 'step');
});

test('steps of a language model still in its first epochs are steps, not epochs', () => {
  assert.equal(xAxis(12, 30, 43.3, 1).unit, 'step'); // step 12 while epoch 1 of 30 runs
  assert.equal(xAxis(12, 30, 43.3, 12).unit, 'epoch'); // a graph trainer at epoch 12
});
