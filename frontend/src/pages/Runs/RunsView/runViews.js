// The data behind the core's viewers (RunViews.jsx, D27 §6): chart series, episode returns and the 3D point view.

/** A chart view's series in XYChart's shape. */
export const chartSeries = (view) =>
  (view.series || []).map((s, i) => ({ id: `${i}`, label: s.name, points: s.points.map(([x, y]) => ({ x, y })) }));

/** The return after each step of an episode (the running sum of rewards). */
export function episodeReturns(steps) {
  let total = 0;
  return (steps || []).map((s) => { total += Number(s.reward) || 0; return total; });
}

/** An action as text: a choice, a number, or a list of numbers. */
export const actionText = (action) => (Array.isArray(action)
  ? `[${action.map((v) => (Number.isInteger(v) ? v : Number(v).toFixed(3))).join(', ')}]`
  : String(action));

/** The points centred and scaled into [-1, 1], so any cloud fills the view. */
export function normalizePoints(points) {
  if (!points?.length) return [];
  const mid = [0, 1, 2].map((a) => (Math.min(...points.map((p) => p[a])) + Math.max(...points.map((p) => p[a]))) / 2);
  const span = Math.max(1e-9, ...points.map((p) => Math.max(...[0, 1, 2].map((a) => Math.abs(p[a] - mid[a])))));
  return points.map((p) => p.map((v, a) => (v - mid[a]) / span));
}

/** Points turned by `yaw` (around the vertical axis) and `pitch`, as [x, y, depth] on screen (y up). */
export function projectPoints(points, yaw, pitch) {
  const [cy, sy, cp, sp] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
  return points.map(([x, y, z]) => {
    const x1 = x * cy + z * sy;
    const z1 = -x * sy + z * cy;
    return [x1, y * cp - z1 * sp, y * sp + z1 * cp];
  });
}

/** Each distinct label's colour index, in order of first appearance. */
export function labelIndex(labels) {
  const seen = new Map();
  for (const label of labels || []) if (!seen.has(label)) seen.set(label, seen.size);
  return seen;
}

/** Whether a clip file plays as a video (else it is an animated picture). */
export const isVideo = (file) => /\.(mp4|webm)$/i.test(file || '');
