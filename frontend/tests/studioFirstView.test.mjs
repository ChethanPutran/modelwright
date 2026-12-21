// The first view of a Model Studio graph: 100 % when it fits, fitted when that stays readable, else from the top.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { firstView, READABLE_ZOOM } = await import('../src/pages/ModelStudio/firstView.js');
const canvas = { width: 700, height: 700 };

test('a graph that fits the canvas stays at 100 % where its layout puts it', () => {
  assert.deepEqual(firstView({ x: 10, y: 10, width: 300, height: 400 }, canvas), { viewport: { x: 0, y: 0, zoom: 1 } });
});

test('a somewhat larger graph is fitted to the canvas', () => {
  assert.deepEqual(firstView({ x: 0, y: 0, width: 300, height: 800 }, canvas), { fit: true });
});

test('a tall graph is shown at the readable zoom from its top, centred sideways', () => {
  const { viewport } = firstView({ x: 100, y: 0, width: 200, height: 1900 }, canvas);
  assert.equal(viewport.zoom, READABLE_ZOOM);
  assert.equal(viewport.y, 0.05 * 700); // the top of the graph sits one padding below the top edge
  assert.equal(viewport.x, 350 - 200 * READABLE_ZOOM); // its centre is the canvas centre
});

test('a graph whose layout starts above the canvas is brought to its top', () => {
  const { viewport } = firstView({ x: 0, y: -100, width: 200, height: 1900 }, canvas);
  assert.equal(viewport.y, 0.05 * 700 + 100 * READABLE_ZOOM);
});
