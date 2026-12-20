import assert from 'node:assert/strict';
import { test } from 'node:test';

const { sortRows } = await import('../src/pages/Datasets/Explorer/sortRows.js');
const rows = [[10, 'b'], [2, 'a'], [null, 'c'], [33, null]];

test('numbers sort by value and blanks stay last in both directions', () => {
  assert.deepEqual(sortRows(rows, 0).map((r) => r[0]), [2, 10, 33, null]);
  assert.deepEqual(sortRows(rows, 0, 'desc').map((r) => r[0]), [33, 10, 2, null]);
});

test('text sorts naturally and no column keeps the file order', () => {
  assert.deepEqual(sortRows(rows, 1).map((r) => r[1]), ['a', 'b', 'c', null]);
  assert.equal(sortRows(rows, null), rows);
  assert.deepEqual(sortRows([['x2'], ['x10'], ['x1']], 0).map((r) => r[0]), ['x1', 'x2', 'x10']);
});
