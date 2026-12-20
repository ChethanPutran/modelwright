// Display helpers of the dataset profile (tables, time series, text): plain functions, so they can be tested.
import { formatDuration } from './format.js';

const KIND_LABELS = { numeric: 'Number', boolean: 'Yes / no', datetime: 'Time', categorical: 'Category', id: 'ID', text: 'Text' };

/** A column kind as a short label. */
export const kindLabel = (kind) => KIND_LABELS[kind] || kind;

/** A share 0..1 as "12.5%" ("0%" for none, "<0.1%" for a sliver). */
export function percent(share) {
  if (typeof share !== 'number' || !Number.isFinite(share) || share <= 0) return '0%';
  if (share < 0.001) return '<0.1%';
  return `${(share * 100).toFixed(share < 0.1 ? 1 : 0)}%`;
}

/** A number for a table cell: whole numbers as they are, others to 3 significant digits; '—' when missing. */
export function figure(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  if (Number.isInteger(value)) return value.toLocaleString();
  return Number(value.toPrecision(3)).toLocaleString();
}

/** The time between two points ("1 hour", "15 minutes", "3 days"); '' when unknown. */
export function stepLabel(seconds) {
  if (typeof seconds !== 'number' || !Number.isFinite(seconds) || seconds <= 0) return '';
  const units = [['day', 86400], ['hour', 3600], ['minute', 60]];
  for (const [name, size] of units) {
    if (seconds >= size && Number.isInteger(seconds / size)) {
      const n = seconds / size;
      return `${n} ${name}${n === 1 ? '' : 's'}`;
    }
  }
  return formatDuration(seconds);
}

/** What a series' trend says in a few words, from the slope per step and how much a straight line explains. */
export function trendLabel(series) {
  const strength = series.trend_strength;
  if (strength == null || series.trend_per_step == null) return '—';
  if (strength < 0.05) return 'none';
  return `${series.trend_per_step > 0 ? 'rising' : 'falling'} (${percent(strength)} of variance)`;
}

/** Seasonality as "24 steps · 1 day (0.97)" (the time part when the step is known), or "none" when the autocorrelation
 * is weak (< 0.3). */
export function seasonLabel(series, stepSeconds) {
  if (series.seasonal_period == null || (series.seasonal_strength ?? 0) < 0.3) return 'none';
  const span = stepSeconds ? stepLabel(stepSeconds * series.seasonal_period) : '';
  return `${series.seasonal_period} steps${span ? ` · ${span}` : ''} (${series.seasonal_strength.toFixed(2)})`;
}

/** The Dickey-Fuller verdict as words, with its statistic: "stationary (-3.87)". */
export function stationarityLabel(result) {
  if (!result) return '—';
  return `${result.stationary ? 'stationary' : 'not stationary'} (${figure(result.statistic)})`;
}

/** Correlation matrix values as 0..1 shades (the size of the correlation, whatever its sign). */
export const correlationShades = (matrix) => matrix.map((row) => row.map((v) => (v == null ? 0 : Math.min(1, Math.abs(v)))));

/** The columns a target can be: everything except IDs, free text and times. */
export const targetCandidates = (columns) => columns.filter((c) => !['id', 'text', 'datetime'].includes(c.kind));

/** What a column holds in a few words, for the column table. */
export function columnSummary(column) {
  const n = column.numeric;
  if (n && n.min != null) {
    const spread = n.std != null ? ` ± ${figure(n.std)}` : '';
    const outliers = n.outliers ? ` · ${n.outliers} outlier${n.outliers === 1 ? '' : 's'}` : '';
    return `${figure(n.min)} to ${figure(n.max)} · mean ${figure(n.mean)}${spread}${outliers}`;
  }
  const top = column.categories?.top_values?.[0];
  if (top) return `most common "${top.value}" (${percent(top.share)})${column.distinct > 1 ? ` of ${column.distinct.toLocaleString()}` : ''}`;
  return '';
}

/** A timestamp from the API ("2025-01-01T00:00:00") with a space instead of the T. */
export const stamp = (iso) => (iso ? iso.replace('T', ' ') : '');
