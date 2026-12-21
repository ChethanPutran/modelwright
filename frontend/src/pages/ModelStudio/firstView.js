// The viewport a graph is first shown in (Model Studio): a graph that fits the canvas at 100 % stays where its layout
// puts it; a larger one is fitted, but never below READABLE_ZOOM, because below it the text of a card cannot be read.
// A graph too tall for that zoom is shown from its top (its inputs); "Fit view" still shows all of it.

export const FIT_PADDING = 0.05;
// The smallest zoom the first view of a graph uses.
export const READABLE_ZOOM = 0.75;

/**
 * `bounds` {x, y, width, height} are the graph's in canvas units, `canvas` {width, height} the canvas in pixels.
 * Returns { viewport: {x, y, zoom} } to set, or { fit: true } when the graph should simply be fitted to the canvas.
 */
export function firstView(bounds, canvas) {
  const fits = bounds.x >= 0 && bounds.y >= 0 && bounds.x + bounds.width <= canvas.width && bounds.y + bounds.height <= canvas.height;
  if (fits) return { viewport: { x: 0, y: 0, zoom: 1 } };
  const room = 1 - 2 * FIT_PADDING;
  const fit = Math.min(1, (room * canvas.width) / bounds.width, (room * canvas.height) / bounds.height);
  if (fit >= READABLE_ZOOM) return { fit: true };
  return {
    viewport: {
      x: canvas.width / 2 - (bounds.x + bounds.width / 2) * READABLE_ZOOM,
      y: FIT_PADDING * canvas.height - bounds.y * READABLE_ZOOM,
      zoom: READABLE_ZOOM,
    },
  };
}
