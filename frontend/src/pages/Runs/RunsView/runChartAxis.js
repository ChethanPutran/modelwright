// The x axis of the run chart (RunChart.jsx). Pure, so it is tested without React.

/**
 * The axis from 0: `fits` units (the design's 15 px per epoch) while the run fits, wider for a longer run, with about
 * five round ticks. Points are by the trainer's step: a graph trainer's step is its epoch, a language-model trainer
 * counts optimizer steps (reported every few steps), so the axis says "epoch" only while the points stay within the
 * epoch the run has reached (`current`; without it, within the run's epochs), else "step".
 */
export function xAxis(last, epochs, fits, current = null) {
  const xMax = Math.max(fits, last * 1.05, epochs || 0);
  const every = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000].find((t) => xMax / t <= 5) ?? Math.ceil(xMax / 5);
  const labelRoom = xMax * 0.86; // keep the tick labels clear of the axis name at the right end
  const ticks = [];
  for (let t = 0; t <= labelRoom; t += every) ticks.push({ value: t, label: String(t), anchor: 'start' });
  const reached = current ?? epochs;
  const unit = reached && last <= reached ? 'epoch' : 'step';
  return { xMax, ticks, unit };
}

// The smallest round top within 5 % of the largest value (the design lets a 1.55 start rise just above a 1.5 top).
const niceTop = (v) => [0.01, 0.1, 0.5, 1, 1.5, 2, 3, 5, 10].find((t) => t >= v * 0.95) ?? v;
const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumSignificantDigits: 2 });

/** The y axis: thirds of the scale from 0 to a round top, or from the lowest value when some are below 0 (an R²). */
export function valueAxis(values) {
  const top = niceTop(Math.max(...values, 0));
  const min = Math.min(...values, 0);
  const span = top - min;
  const format = (n) => {
    if (n === 0) return '0';
    if (span < 0.1) return n.toExponential(0);
    return Math.abs(n) >= 1000 ? compact.format(n) : n.toFixed(1);
  };
  return { domain: [min, top], ticks: [0, 1, 2, 3].map((i) => min + (span * i) / 3), format };
}
