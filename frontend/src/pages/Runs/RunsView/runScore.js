// The validation score a training run reports: accuracy for a classifier, R² for a regression, perplexity for a
// language model. A run that has reported none yet has no score, so the screen shows no empty "accuracy" for it.
import { metricNote } from '../../../utils/metricFormat.js';

const SCORES = [
  { key: 'val_accuracy', label: 'Validation accuracy', short: 'Accuracy', higherIsBetter: true },
  { key: 'val_r2', label: 'Validation R²', short: 'R²', higherIsBetter: true },
  { key: 'val_perplexity', label: 'Validation perplexity', short: 'Perplexity', higherIsBetter: false },
];

/** The first score the run's `series` ({ metric: [[x, y], ...] }) holds, or null. */
export const runScore = (series) => SCORES.find((s) => series?.[s.key]?.length) || null;

/** The line under the score: a warning about the value, else its change against the previous run ({ text, good }). */
export function scoreHint(score, value, previous) {
  const note = metricNote(score.key, value);
  if (note) return { text: note, good: false };
  if (previous?.headline_metric?.name !== score.key) return null;
  const gain = value - previous.headline_metric.value;
  return {
    text: `${gain >= 0 ? '+' : '−'}${Math.abs(gain).toFixed(3)} vs run #${previous.run_number}`,
    good: gain === 0 || (gain > 0) === score.higherIsBetter,
  };
}
