import test from 'node:test';
import assert from 'node:assert/strict';
import { offsetPage } from '../src/utils/offsetPage.js';

test('a full page points at the next offset', async () => {
  const calls = [];
  const load = offsetPage(2, async (params) => { calls.push(params); return ['a', 'b']; });
  assert.deepEqual(await load(null), { items: ['a', 'b'], next: 2 });
  assert.deepEqual(await load(2), { items: ['a', 'b'], next: 4 });
  assert.deepEqual(calls, [{ limit: 2, offset: 0 }, { limit: 2, offset: 2 }]);
});

test('a short page is the last one', async () => {
  const load = offsetPage(3, async () => ['a']);
  assert.deepEqual(await load(6), { items: ['a'], next: null });
});
