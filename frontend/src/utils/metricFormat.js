// Number and time formatting for metrics, deltas, shares and chart series.

/** A metric value with fixed decimals; '—' when missing. */
export function formatMetric(value, digits = 3) {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '—';
}

/** A signed difference, e.g. "+0.021" or "−0.008" (a real minus sign); '' when missing. */
export function formatDelta(value, digits = 3) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '';
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return `±${text}`;
  return value > 0 ? `+${text}` : `−${text}`;
}

/** Theme colour of a difference: better is success, worse is error, none is secondary text. */
export function deltaColor(value, higherIsBetter = true) {
  if (typeof value !== 'number' || value === 0) return 'text.secondary';
  return (value > 0) === higherIsBetter ? 'success.main' : 'error.main';
}

/** A 0..1 share as a percentage, e.g. 0.002 -> "0.2%". */
export function formatPercent(share, digits = 1) {
  if (typeof share !== 'number' || !Number.isFinite(share)) return '—';
  const value = share * 100;
  return `${value.toFixed(value !== 0 && Math.abs(value) < 10 ? digits : 0)}%`;
}

/** A key such as "macro_f1" as words ("Macro f1"), for metric keys the API sends without a label. */
export function keyLabel(key) {
  const text = String(key || '').replace(/_/g, ' ');
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** The short form of a deployment id: "7f3a2c1e-..." -> "dep-7f3a". */
export const shortDeploymentId = (id) => (id ? `dep-${String(id).slice(0, 4)}` : '');

/** How long ago an ISO time was, as "3 min", "5 h" or "2 days"; '' when missing. */
export function sinceText(iso, now = Date.now()) {
  const t = iso ? new Date(iso).getTime() : NaN;
  if (Number.isNaN(t)) return '';
  const minutes = Math.max(0, Math.round((now - t) / 60000));
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours} h`;
  const days = Math.floor(hours / 24);
  const rest = hours % 24;
  return `${days} ${days === 1 ? 'day' : 'days'}${rest ? ` ${rest} h` : ''}`;
}

/** API time points ({ t, v }) as LineChart points ({ t, value }), without empty buckets. */
export const chartPoints = (points) => (points || []).filter((p) => typeof p.v === 'number').map((p) => ({ t: p.t, value: p.v }));

/** A round top for a chart's y axis a little above the largest value (e.g. 140 -> 200, 91 -> 100). */
export function niceMax(values) {
  const max = Math.max(0, ...values) * 1.1 || 1;
  const step = 10 ** Math.floor(Math.log10(max));
  return Math.ceil(max / step) * step;
}

/** What a value means where the number alone misleads: an R² below 0; '' otherwise. */
export const metricNote = (key, value) => (
  /^(val_)?r2$/.test(key) && typeof value === 'number' && value < 0 ? 'worse than guessing the mean' : ''
);
