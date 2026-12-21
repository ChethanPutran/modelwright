// Alignment guides for dragging cards on a canvas (as in a slide editor): while a card is dragged, its left, centre and
// right edges snap to those of the other cards, and likewise its top, middle and bottom; a dotted line is drawn along
// each alignment. Pure functions over positions, shared by the three canvases (pipeline, data pipeline, model graph).

export const DEFAULT_SIZE = { w: 170, h: 70 };
export const SNAP_PX = 6; // how close (on screen) an edge must come to snap

const sizeOf = (node) => ({
  w: node.measured?.width ?? node.width ?? DEFAULT_SIZE.w,
  h: node.measured?.height ?? node.height ?? DEFAULT_SIZE.h,
});

const lines = (start, size) => [start, start + size / 2, start + size];

// The offset that brings the nearest pair of lines together, when one is within `limit`.
function nearest(mine, theirs, limit) {
  let best = null;
  mine.forEach((a) => theirs.forEach((b) => {
    const d = b - a;
    if (Math.abs(d) <= limit && (best === null || Math.abs(d) < Math.abs(best))) best = d;
  }));
  return best;
}

/**
 * Where a dragged card snaps and which guide lines to draw.
 * `moving` {x, y, w, h} (flow coordinates), `others` [{id, x, y, w, h}], `zoom` the canvas zoom.
 * Returns {dx, dy, guides}: add dx, dy to the position; each guide is {axis: 'x' | 'y', at, from, to} (a vertical line
 * at x = `at` for axis 'x', running from y = `from` to `to`; a horizontal line for axis 'y').
 */
export function alignment(moving, others, zoom = 1) {
  const limit = SNAP_PX / (zoom || 1);
  let dx = 0;
  let dy = 0;
  let bestX = null;
  let bestY = null;
  others.forEach((o) => {
    const x = nearest(lines(moving.x, moving.w), lines(o.x, o.w), limit);
    if (x !== null && (bestX === null || Math.abs(x) < Math.abs(bestX))) bestX = x;
    const y = nearest(lines(moving.y, moving.h), lines(o.y, o.h), limit);
    if (y !== null && (bestY === null || Math.abs(y) < Math.abs(bestY))) bestY = y;
  });
  if (bestX !== null) dx = bestX;
  if (bestY !== null) dy = bestY;
  const at = { x: moving.x + dx, y: moving.y + dy, w: moving.w, h: moving.h };
  const guides = [];
  const near = (a, b) => Math.abs(a - b) < 0.5;
  others.forEach((o) => {
    lines(at.x, at.w).forEach((a) => lines(o.x, o.w).forEach((b) => {
      if (near(a, b)) guides.push({ axis: 'x', at: b, from: Math.min(at.y, o.y), to: Math.max(at.y + at.h, o.y + o.h) });
    }));
    lines(at.y, at.h).forEach((a) => lines(o.y, o.h).forEach((b) => {
      if (near(a, b)) guides.push({ axis: 'y', at: b, from: Math.min(at.x, o.x), to: Math.max(at.x + at.w, o.x + o.w) });
    }));
  });
  // One line per position and axis, spanning every card on it.
  const merged = [];
  guides.forEach((g) => {
    const same = merged.find((m) => m.axis === g.axis && near(m.at, g.at));
    if (same) {
      same.from = Math.min(same.from, g.from);
      same.to = Math.max(same.to, g.to);
    } else merged.push({ ...g });
  });
  return { dx, dy, guides: merged };
}

/**
 * Snap the position changes of a drag. `changes` are React Flow node changes, `nodes` the current nodes. Returns the
 * changes with the dragged card's position moved onto the guides, and calls `onGuides` with the lines to draw (none once
 * the drag ends). A card dragged with others selected is left alone: the group moves as it is.
 */
export function snapChanges(changes, nodes, zoom, onGuides) {
  const moving = changes.filter((c) => c.type === 'position' && c.dragging && c.position);
  if (changes.some((c) => c.type === 'position' && c.dragging === false)) onGuides([]);
  if (moving.length !== 1) return changes;
  const [change] = moving;
  const self = nodes.find((n) => n.id === change.id);
  if (!self) return changes;
  const { w, h } = sizeOf(self);
  const others = nodes.filter((n) => n.id !== change.id && !n.hidden).map((n) => ({ id: n.id, x: n.position.x, y: n.position.y, ...sizeOf(n) }));
  const { dx, dy, guides } = alignment({ x: change.position.x, y: change.position.y, w, h }, others, zoom);
  onGuides(guides);
  return changes.map((c) => (c === change ? { ...c, position: { x: change.position.x + dx, y: change.position.y + dy } } : c));
}

/** A position for a new card of `size` centred on `centre` (flow coordinates), moved down and right in steps until it
 * no longer covers another card exactly. */
export function centredPosition(centre, nodes, size = DEFAULT_SIZE, step = 24) {
  let x = Math.round(centre.x - size.w / 2);
  let y = Math.round(centre.y - size.h / 2);
  const taken = (px, py) => nodes.some((n) => Math.abs(n.position.x - px) < step / 2 && Math.abs(n.position.y - py) < step / 2);
  for (let i = 0; i < 50 && taken(x, y); i += 1) {
    x += step;
    y += step;
  }
  return { x, y };
}
