// An experiment's numbers as text (the Compare screen's experiment view). Pure functions, no React.
const DIGITS = 4;
const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 });
const fixed = (v) => v.toFixed(DIGITS);
const signed = (v) => `${v > 0 ? '+' : ''}${fixed(v)}`;

/** A metric's name as it is read: 'macro_f1' -> 'macro f1'. */
export const metricName = (metric) => String(metric || '').replaceAll('_', ' ');

/** An arm's metric: '0.8710 (0.8667 to 0.8753)', the mean alone with one run, '—' before any run completed. */
export const meanText = (summary) => {
  if (!summary) return '—';
  return summary.ci_low == null ? fixed(summary.mean) : `${fixed(summary.mean)} (${fixed(summary.ci_low)} to ${fixed(summary.ci_high)})`;
};

/** The difference to the baseline, with its interval. */
export const differenceText = (c) => {
  if (!c) return '—';
  return c.ci_low == null ? signed(c.mean_difference) : `${signed(c.mean_difference)} (${signed(c.ci_low)} to ${signed(c.ci_high)})`;
};

/** What the difference means: { label, tone }. Which way is better comes from the experiment's `direction`. */
export const verdict = (c, direction) => {
  if (!c) return null;
  if (c.significant == null) return { label: 'Needs more seeds', tone: 'neutral' };
  const holdsZero = c.ci_low <= 0 && c.ci_high >= 0;
  // With fewer than 5 seeds the server never calls a difference significant, even when the interval leaves out 0.
  if (!c.significant) return { label: holdsZero ? 'Not significant' : 'Needs more seeds', tone: 'neutral' };
  const better = direction === 'minimize' ? c.mean_difference < 0 : c.mean_difference > 0;
  return better ? { label: 'Better', tone: 'success' } : { label: 'Worse', tone: 'error' };
};

/** How the verdict was reached, for the tooltip and the note under the table. */
export const methodText = (c) => {
  if (!c?.method) return 'One shared seed: no interval';
  const test = c.method === 'paired_t' ? 'paired t-test' : 'bootstrap, too few seeds to call a difference';
  const p = c.p_value < 0.001 ? 'p < 0.001' : `p = ${c.p_value.toFixed(3)}`;
  return `${p}, ${test} over ${c.differences.length} seeds`;
};

/** A count or compute estimate, short ('13.0K'); '—' when it is not known. */
export const amount = (v) => (v == null ? '—' : compact.format(v));
