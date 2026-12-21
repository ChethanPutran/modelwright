// Alignment guides for dragging cards: snapping onto another card's edges or centre and the lines to draw.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const g = await import('../src/utils/alignGuides.js');

const card = (id, x, y, w = 100, h = 60) => ({ id, x, y, w, h });

test('a card near the left edge of another snaps onto it and a vertical guide is drawn', () => {
  const r = g.alignment({ x: 103, y: 200, w: 100, h: 60 }, [card('a', 100, 0)], 1);
  assert.equal(r.dx, -3);
  assert.equal(r.dy, 0);
  assert.deepEqual(r.guides.find((l) => l.axis === 'x'), { axis: 'x', at: 100, from: 0, to: 260 });
});

test('centres line up too, and the snap range shrinks as the canvas zooms in', () => {
  const centred = g.alignment({ x: 20, y: 104, w: 60, h: 40 }, [card('a', 0, 100, 100, 60)], 1);
  assert.equal(centred.dy, -4); // the top edge (104) snaps onto the other card's top (100)
  const zoomedIn = g.alignment({ x: 20, y: 104, w: 60, h: 40 }, [card('a', 0, 100, 100, 60)], 4);
  assert.equal(zoomedIn.dy, 0);
});

test('nothing near means no snap and no guides', () => {
  const r = g.alignment({ x: 500, y: 500, w: 100, h: 60 }, [card('a', 0, 0)], 1);
  assert.deepEqual(r, { dx: 0, dy: 0, guides: [] });
});

test('snapChanges moves a single dragged card and clears the guides when the drag ends', () => {
  const nodes = [{ id: 'a', position: { x: 100, y: 0 }, width: 100, height: 60 }, { id: 'b', position: { x: 300, y: 200 }, width: 100, height: 60 }];
  let shown = null;
  const out = g.snapChanges([{ type: 'position', id: 'b', position: { x: 102, y: 200 }, dragging: true }], nodes, 1, (l) => { shown = l; });
  assert.deepEqual(out[0].position, { x: 100, y: 200 });
  assert.ok(shown.length > 0);
  g.snapChanges([{ type: 'position', id: 'b', dragging: false }], nodes, 1, (l) => { shown = l; });
  assert.deepEqual(shown, []);
});

test('a new card is centred on the point and stepped aside from a card already there', () => {
  assert.deepEqual(g.centredPosition({ x: 500, y: 300 }, [], { w: 100, h: 60 }), { x: 450, y: 270 });
  assert.deepEqual(g.centredPosition({ x: 500, y: 300 }, [{ position: { x: 450, y: 270 } }], { w: 100, h: 60 }), { x: 474, y: 294 });
});
