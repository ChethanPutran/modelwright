// The Compare screen's experiment view: means with intervals, and what a difference to the baseline is called.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const t = await import('../src/pages/Runs/Compare/experimentText.js');
const k = await import('../src/pages/Runs/Compare/compareKinds.js');

const difference = {
  differences: [1, 2, 3, 4, 5].map((seed) => ({ seed, difference: 0.01 })),
  mean_difference: 0.0106, ci_low: 0.0069, ci_high: 0.0143, p_value: 0.0013, method: 'paired_t', significant: true,
};

test('a mean shows its interval, and stands alone with one run', () => {
  assert.equal(t.meanText({ n: 5, mean: 0.8706, ci_low: 0.8664, ci_high: 0.8748 }), '0.8706 (0.8664 to 0.8748)');
  assert.equal(t.meanText({ n: 1, mean: 0.5, ci_low: null, ci_high: null }), '0.5000');
  assert.equal(t.meanText(undefined), '—');
  assert.equal(t.differenceText(difference), '+0.0106 (+0.0069 to +0.0143)');
});

test('better and worse follow the direction of the metric', () => {
  assert.equal(t.verdict(difference, 'maximize').label, 'Better');
  assert.equal(t.verdict(difference, 'minimize').label, 'Worse');
});

test('an interval that holds 0 is not significant, and too few seeds say nothing', () => {
  assert.equal(t.verdict({ ...difference, ci_low: -0.002, significant: false }, 'maximize').label, 'Not significant');
  assert.equal(t.verdict({ ...difference, method: 'bootstrap', significant: false }, 'maximize').label, 'Needs more seeds');
  assert.equal(t.verdict({ ...difference, significant: null }, 'maximize').label, 'Needs more seeds');
  assert.equal(t.verdict(undefined, 'maximize'), null);
});

test('the note names the test and its p-value', () => {
  assert.equal(t.methodText(difference), 'p = 0.001, paired t-test over 5 seeds');
  assert.match(t.methodText({ ...difference, p_value: 0.0000004 }), /^p < 0.001/);
  assert.match(t.methodText({ ...difference, method: 'bootstrap' }), /too few seeds/);
  assert.equal(t.methodText({ ...difference, method: null }), 'One shared seed: no interval');
});

test('a saved comparison opens its experiment or its runs', () => {
  assert.equal(k.savedPath({ experiment_id: 'exp_1', kind: 'train', run_ids: [] }), '/compare?experiment=exp_1');
  assert.equal(k.savedPath({ experiment_id: null, kind: 'train', run_ids: ['a', 'b'] }), '/compare?kind=train&runs=a,b');
});
