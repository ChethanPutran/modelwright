// How the Sweeps screen writes a sweep's strategy, objective and parameter values.
import { compactNumber } from '../../utils/format.js';

export const STRATEGY = { grid: 'Grid search', random: 'Random search', bayesian: 'Bayesian search' };
export const DIRECTION = { maximize: 'maximise', minimize: 'minimise' };

/** A parameter value: small floats in exponent form (3e-4), the rest as they are. `digits` decimals in the mantissa. */
export const paramValue = (v, digits = 0) => compactNumber(v, { digits });

/** 'lr 3e-4 · batch 32 · r 16' with the search space's short labels. */
export const paramSummary = (params, space) =>
  space.filter((p) => p.key in params).map((p) => `${p.short_label || p.label} ${paramValue(params[p.key])}`).join(' · ');

/** Orders trials best first for the sweep's direction; trials without a score come last. */
export const byObjective = (direction) => (a, b) => {
  if (a.objective_value == null || b.objective_value == null) return (a.objective_value == null) - (b.objective_value == null);
  return direction === 'minimize' ? a.objective_value - b.objective_value : b.objective_value - a.objective_value;
};

export const objectiveText = (v) => (v == null ? '—' : Number(v).toFixed(3));

/** 'about 2 h left' / 'about 40 min left'. */
export const etaText = (seconds) => {
  if (!seconds) return undefined;
  return seconds >= 3600 ? `about ${Math.round(seconds / 3600)} h left` : `about ${Math.max(1, Math.round(seconds / 60))} min left`;
};

/** Powers of ten between low and high, as axis ticks of a log-scaled parameter. */
// A log axis padded out to whole half decades (1e-5 .. 3e-3 is drawn over 1e-5 .. 10^-2.5).
export const halfDecadeDomain = (low, high) => [
  10 ** (Math.floor(Math.log10(low) * 2 + 1e-9) / 2),
  10 ** (Math.ceil(Math.log10(high) * 2 - 1e-9) / 2),
];

export const decadeTicks = (low, high) => {
  const out = [];
  for (let e = Math.ceil(Math.log10(low) - 1e-9); e <= Math.floor(Math.log10(high) + 1e-9); e += 1) {
    out.push({ value: 10 ** e, label: `1e${e}`, anchor: 'middle' });
  }
  return out;
};

const numberOrText = (t) => (t !== '' && Number.isFinite(Number(t)) ? Number(t) : t);

/**
 * The New Sweep form's body as SweepCreate wants it: each search-space row labelled with its setting's name (from the
 * form's own options), a choice keeping its values (numbers where they are numbers) and a range its low and high.
 */
export function sweepBody(body, fields) {
  const rows = fields.find((f) => f.key === 'search_space')?.item_fields || [];
  const settings = rows.find((f) => f.key === 'key')?.options || [];
  const search_space = (body.search_space || []).map(({ key, kind, values, low, high }) => ({
    key,
    label: settings.find((o) => o.value === key)?.label || key,
    kind,
    ...(kind === 'choice' ? { values: (values || []).map(numberOrText) } : { low, high }),
  }));
  return { ...body, search_space };
}
