// The score a training run shows: the metric it reported, never an empty accuracy (ISS-0669).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { runScore, scoreHint } = await import('../src/pages/Runs/RunsView/runScore.js');

test('a regression shows its R², a classifier its accuracy, a run without a score none', () => {
  assert.equal(runScore({ val_loss: [[1, 2]], val_r2: [[1, 0.4]] }).label, 'Validation R²');
  assert.equal(runScore({ val_accuracy: [[1, 0.9]] }).label, 'Validation accuracy');
  assert.equal(runScore({ val_loss: [[1, 2]], val_accuracy: [] }), null);
  assert.equal(runScore(undefined), null);
});

test('an R² below 0 says what it means', () => {
  assert.deepEqual(scoreHint(runScore({ val_r2: [[1, -3]] }), -3, null), { text: 'worse than guessing the mean', good: false });
});

test('the change against the previous run needs the same metric, and a lower perplexity is better', () => {
  const ppl = runScore({ val_perplexity: [[1, 40]] });
  const previous = { run_number: 3, headline_metric: { name: 'val_perplexity', value: 50 } };
  assert.deepEqual(scoreHint(ppl, 40, previous), { text: '−10.000 vs run #3', good: true });
  assert.equal(scoreHint(runScore({ val_accuracy: [[1, 0.9]] }), 0.9, previous), null);
});
