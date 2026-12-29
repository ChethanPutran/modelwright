import test from 'node:test';
import assert from 'node:assert/strict';
import {
  chartSeries, isVideo, labelIndex, normalizePoints, projectPoints,
} from '../src/pages/Runs/RunsView/runViews.js';
import { actionText, episodeReturns } from '../src/utils/episodes.js';

test('a chart view becomes XYChart series', () => {
  const view = { series: [{ name: 'return', points: [[1, -2], [2, 0.5]] }] };
  assert.deepEqual(chartSeries(view), [{ id: '0', label: 'return', points: [{ x: 1, y: -2 }, { x: 2, y: 0.5 }] }]);
});

test('an episode shows its return so far and each action as text', () => {
  assert.deepEqual(episodeReturns([{ reward: -0.5 }, { reward: 1 }, { reward: 2 }]), [-0.5, 0.5, 2.5]);
  assert.equal(actionText('right'), 'right');
  assert.equal(actionText([1, 0.12345]), '[1, 0.123]');
});

test('points fill the view and turn without changing their distance from the centre', () => {
  const unit = normalizePoints([[10, 0, 0], [12, 4, 0], [14, 0, 2]]);
  assert.deepEqual(unit[0], [-1, -1, -0.5]);
  assert.ok(unit.flat().every((v) => v >= -1 && v <= 1));
  const [turned] = projectPoints([[1, 0, 0]], Math.PI / 2, 0);
  assert.ok(Math.abs(turned[0]) < 1e-9 && Math.abs(Math.hypot(...turned) - 1) < 1e-9);
  assert.deepEqual(normalizePoints([]), []);
});

test('labels get colours in order of first appearance, and videos are told from animations', () => {
  assert.deepEqual([...labelIndex(['wall', 'floor', 'wall'])], [['wall', 0], ['floor', 1]]);
  assert.ok(isVideo('a/b.MP4') && !isVideo('clip.webp'));
});
