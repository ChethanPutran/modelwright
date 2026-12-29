// Value axes of the metric charts. The designs grid an accuracy-like metric at a fixed step (0.05, 0.2); a loss in the
// thousands needs a wider one, or the chart would draw hundreds of thousands of gridlines (ISS-0665).

const MOST_LINES = 20; // more gridlines than this at the design's step: widen it
const LINES = 5; // about how many a widened or narrowed scale gets

/** The gridline step for a span of values: the design's `base` where that gives 1 to `most` lines, else a round one. */
export function gridStep(span, base, most = MOST_LINES) {
  if (!(span > 0) || (span >= base && span <= base * most)) return base;
  const raw = span / LINES;
  const mag = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw * (1 - 1e-9));
}

const decimalsOf = (step) => Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
const round = (v) => Number(v.toPrecision(12));

/** A tick label: at least `digits` decimals for a small step, "65K" for thousands. */
function tickFormat(step, digits) {
  if (step >= 100) {
    const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumSignificantDigits: 4 });
    return (v) => compact.format(v);
  }
  const places = step >= 1 ? 0 : Math.max(digits, decimalsOf(step));
  return (v) => v.toFixed(places);
}

/** The objective axis of a sweep: from the step below the lowest value to a little above the highest. */
export function objectiveAxis(values) {
  if (!values.length) return {};
  const min = Math.min(...values);
  const max = Math.max(...values);
  const step = gridStep(max - min, 0.05);
  const lo = round(Math.floor(min / step + 1e-9) * step);
  const hi = max > lo ? max + (max - lo) * 0.08 : lo + step;
  const yTicks = [];
  for (let i = 1; lo + i * step <= hi + step * 1e-9; i += 1) yTicks.push(round(lo + i * step));
  return { yDomain: [lo, hi], yTicks, yFormat: tickFormat(step, 2) };
}

/** The axis of compared runs: whole tenths around the data (whole steps on a wider scale), gridlines from the top. */
export function comparisonAxis(values) {
  if (!values.length) return { yDomain: [0, 1], yTicks: [1, 0.8, 0.6, 0.4, 0.2], yFormat: tickFormat(0.2, 1) };
  const min = Math.min(...values);
  const max = Math.max(...values);
  const wide = gridStep(max - min, 0.2);
  const step = wide > 0.2 ? wide : 0.2;
  const edge = wide > 0.2 ? wide : 0.1;
  const lo = round(Math.floor(min / edge + 1e-9) * edge);
  const top = round(Math.ceil(max / edge - 1e-9) * edge);
  const hi = top > lo ? top : lo + edge;
  const yTicks = [];
  for (let i = 0; hi - i * step > lo + step * 1e-9; i += 1) yTicks.push(round(hi - i * step));
  return { yDomain: [lo, hi], yTicks, yFormat: tickFormat(step, 1) };
}

/** The axis of a metric across runs: about a twentieth of room around the values, gridlines every 0.1 (or wider). */
export function runMetricAxis(values) {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const wide = gridStep(max - min, 0.1, 8); // this chart is 140 px high: more lines run into each other
  const step = wide > 0.1 ? wide : 0.1;
  const half = step / 2;
  const lo = round((Math.floor(min / half + 1e-9) - 1) * half);
  const hi = round((Math.ceil(max / half - 1e-9) + 1) * half);
  const yTicks = [];
  for (let i = Math.ceil(lo / step - 1e-9); i * step <= hi + step * 1e-9; i += 1) yTicks.push(round(i * step));
  return { yDomain: [lo, hi], yTicks, yFormat: tickFormat(step, 1) };
}

/** The x axis of compared runs: the design's `fits` epochs, or as far as the longest run went (one that counts steps). */
export const epochDomain = (last, fits) => [1, Math.max(1 + fits, last)];
