// Comparison settings: nested objects as one row per leaf, and the changed part of a value.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { flattenSettings, splitKey, changedSegments } = await import('../src/pages/Runs/Compare/settingsDiff.js');

test('nested objects become one entry per leaf and arrays stay whole', () => {
  const flat = flattenSettings({ lr: 0.1, extra: { a: 1, deep: { b: [1, 2] }, none: {} }, task: { name: 'x' } });
  assert.deepEqual(flat, { lr: 0.1, 'extra.a': 1, 'extra.deep.b': [1, 2], 'extra.none': {}, 'task.name': 'x' });
});

test('a key splits into its setting and the path inside it', () => {
  assert.deepEqual(splitKey('extra.deep.b'), ['extra', 'deep.b']);
  assert.deepEqual(splitKey('lr'), ['lr', '']);
});

test('only the middle of a changed value is marked', () => {
  assert.deepEqual(changedSegments('/models/aaa-1/final', '/models/bbb-2/final'), [
    { text: '/models/', changed: false }, { text: 'aaa-1', changed: true }, { text: '/final', changed: false },
  ]);
  assert.deepEqual(changedSegments('same', 'same'), [{ text: 'same', changed: false }]);
  assert.deepEqual(changedSegments('abc', ''), [{ text: 'abc', changed: true }]);
});
