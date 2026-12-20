// Display helpers of the dataset profile panels in src/utils/datasetProfile.js.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const p = await import('../src/utils/datasetProfile.js');

test('percent shows slivers and whole shares sensibly', () => {
  assert.equal(p.percent(0), '0%');
  assert.equal(p.percent(0.0004), '<0.1%');
  assert.equal(p.percent(0.0456), '4.6%');
  assert.equal(p.percent(0.5), '50%');
  assert.equal(p.percent(undefined), '0%');
});

test('figure keeps whole numbers and rounds the rest', () => {
  assert.equal(p.figure(1200), (1200).toLocaleString());
  assert.equal(p.figure(3.14159), '3.14');
  assert.equal(p.figure(null), '—');
  assert.equal(p.figure(Number.NaN), '—');
});

test('stepLabel names whole units and falls back to a duration', () => {
  assert.equal(p.stepLabel(3600), '1 hour');
  assert.equal(p.stepLabel(900), '15 minutes');
  assert.equal(p.stepLabel(2 * 86400), '2 days');
  assert.equal(p.stepLabel(90), '1m 30s');
  assert.equal(p.stepLabel(0), '');
  assert.equal(p.stepLabel(null), '');
});

test('trend and season labels stay quiet when the signal is weak', () => {
  assert.equal(p.trendLabel({ trend_strength: 0.01, trend_per_step: 0.2 }), 'none');
  assert.equal(p.trendLabel({ trend_strength: 0.43, trend_per_step: -0.002 }), 'falling (43% of variance)');
  assert.equal(p.trendLabel({ trend_strength: null, trend_per_step: null }), '—');
  assert.equal(p.seasonLabel({ seasonal_period: 24, seasonal_strength: 0.97 }), '24 steps (0.97)');
  assert.equal(p.seasonLabel({ seasonal_period: 24, seasonal_strength: 0.97 }, 3600), '24 steps · 1 day (0.97)');
  assert.equal(p.seasonLabel({ seasonal_period: 24, seasonal_strength: 0.1 }), 'none');
  assert.equal(p.seasonLabel({ seasonal_period: null, seasonal_strength: null }), 'none');
});

test('stationarity and correlation shades', () => {
  assert.equal(p.stationarityLabel({ stationary: true, statistic: -3.874 }), 'stationary (-3.87)');
  assert.equal(p.stationarityLabel({ stationary: false, statistic: -0.5 }), 'not stationary (-0.5)');
  assert.equal(p.stationarityLabel(null), '—');
  assert.deepEqual(p.correlationShades([[1, -0.5], [null, 2]]), [[1, 0.5], [0, 1]]);
});

test('only columns a model could predict are offered as a target', () => {
  const columns = [{ name: 'a', kind: 'numeric' }, { name: 'b', kind: 'id' }, { name: 'c', kind: 'text' }, { name: 'd', kind: 'datetime' }, { name: 'e', kind: 'categorical' }];
  assert.deepEqual(p.targetCandidates(columns).map((c) => c.name), ['a', 'e']);
  assert.equal(p.kindLabel('boolean'), 'Yes / no');
  assert.equal(p.kindLabel('mystery'), 'mystery');
});

test('columnSummary describes numbers and categories, and nothing for an empty column', () => {
  const numeric = { distinct: 50, numeric: { min: 18, max: 80, mean: 49.5, std: 17.3, outliers: 2 } };
  assert.equal(p.columnSummary(numeric), '18 to 80 · mean 49.5 ± 17.3 · 2 outliers');
  assert.equal(p.columnSummary({ distinct: 1, numeric: { min: 1, max: 1, mean: 1, std: null, outliers: 1 } }), '1 to 1 · mean 1 · 1 outlier');
  const category = { distinct: 3, categories: { top_values: [{ value: 'basic', share: 0.5 }] } };
  assert.equal(p.columnSummary(category), 'most common "basic" (50%) of 3');
  assert.equal(p.columnSummary({ distinct: 0 }), '');
  assert.equal(p.stamp('2025-01-01T00:00:00'), '2025-01-01 00:00:00');
  assert.equal(p.stamp(null), '');
});
