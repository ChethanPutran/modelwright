// Where a page step's tooltip goes: a corner of the page area where it covers none of the marked controls.

const GAP = 16;

const EDGE = 8;

/** The place nearest to `at` ({ left, top }) where a box of `size` is wholly in `view`, a little off its edges. */
export function keepOnScreen(at, size, view) {
  const within = (value, room) => Math.max(0, Math.min(Math.max(value, EDGE), room - EDGE));
  return { left: within(at.left, view.width - size.width), top: within(at.top, view.height - size.height) };
}

const covers = (card, r) => card.left < r.left + r.width && r.left < card.left + card.width
  && card.top < r.top + r.height && r.top < card.top + card.height;

/**
 * The { left, top } for a card of `size` in `area`; at the bottom on the `prefer`red side unless another
 * place covers fewer of `avoid`.
 */
export function placeCard(size, area, avoid, prefer = 'right') {
  const right = Math.max(area.left, area.left + area.width - size.width - GAP);
  const bottom = Math.max(area.top, area.top + area.height - size.height - GAP);
  const left = Math.min(area.left + GAP, right);
  const top = Math.min(area.top + GAP, bottom);
  const [first, second] = prefer === 'left' ? [left, right] : [right, left];
  const corners = [[first, bottom], [second, bottom], [(left + right) / 2, bottom], [first, top], [second, top]];
  const covered = corners.map(([x, y]) => avoid.filter((r) => covers({ left: x, top: y, ...size }, r)).length);
  const [x, y] = corners[covered.indexOf(Math.min(...covered))];
  return { left: x, top: y };
}
