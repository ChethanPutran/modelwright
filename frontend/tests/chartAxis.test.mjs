// Value axes of the metric charts: the designs' steps for scores, round wider ones for large values (ISS-0665).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { comparisonAxis, epochDomain, gridStep, objectiveAxis, runMetricAxis } = await import('../src/utils/chartAxis.js');
const { valueAxis } = await import('../src/pages/Runs/RunsView/runChartAxis.js');

test('an accuracy sweep keeps the 0.05 grid with two decimals', () => {
  const a = objectiveAxis([0.81, 0.9]);
  assert.equal(a.yDomain[0], 0.8);
  assert.deepEqual(a.yTicks, [0.85, 0.9]);
  assert.equal(a.yFormat(0.85), '0.85');
});

test('losses in the thousands or millions get a handful of gridlines, not one every 0.05', () => {
  for (const values of [[57342.1, 76751.3], [3.1e9, 9.2e9], [12, 480]]) {
    for (const axis of [objectiveAxis, comparisonAxis, runMetricAxis]) {
      const a = axis(values);
      assert.ok(a.yTicks.length >= 2 && a.yTicks.length <= 12, `${axis.name}(${values}) has ${a.yTicks.length} ticks`);
      assert.ok(a.yDomain[0] <= values[0] && a.yDomain[1] >= values[1]);
    }
  }
  assert.equal(objectiveAxis([57342.1, 76751.3]).yFormat(60000), '60K');
});

test('scores close together still get gridlines, and equal ones a scale', () => {
  assert.ok(objectiveAxis([0.0012, 0.0034]).yTicks.length >= 2);
  for (const axis of [objectiveAxis, comparisonAxis, runMetricAxis]) {
    const { yDomain: [lo, hi] } = axis([0.9, 0.9]);
    assert.ok(hi > lo);
  }
  assert.deepEqual(objectiveAxis([]), {});
});

test('compared runs keep tenths and gridlines every 0.2 from the top', () => {
  const a = comparisonAxis([0.43, 0.88]);
  assert.deepEqual(a.yDomain, [0.4, 0.9]);
  assert.deepEqual(a.yTicks, [0.9, 0.7, 0.5]);
});

test('the step is the base one up to 20 lines', () => {
  assert.equal(gridStep(1, 0.05), 0.05);
  assert.equal(gridStep(1.2, 0.05), 0.5);
  assert.equal(gridStep(0, 0.05), 0.05);
});

test('the Overview chart keeps its labels apart', () => {
  assert.deepEqual(runMetricAxis([0.8, 0.95]).yTicks, [0.8, 0.9, 1]);
  assert.ok(runMetricAxis([-3.62, -2.404]).yTicks.length <= 5);
});

test('a run chart draws an R² below 0 inside its axis and shortens large losses', () => {
  const r2 = valueAxis([-3.6, 0.2]);
  assert.deepEqual(r2.domain, [-3.6, 0.5]);
  const loss = valueAxis([57342, 76751]);
  assert.equal(loss.domain[0], 0);
  assert.equal(loss.format(76751), '77K');
  assert.deepEqual(valueAxis([0.4, 1.55]).domain, [0, 1.5]);
});

test('compared runs that count steps are drawn whole', () => {
  assert.deepEqual(epochDomain(12, 34), [1, 35]);
  assert.deepEqual(epochDomain(190, 34), [1, 190]);
});
