// The in-memory copy of what screens last loaded: kept per project, bounded, emptied when the user changes.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const store = new Map();
globalThis.window = { localStorage: { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v), removeItem: (k) => store.delete(k) } };

const { cachedData, rememberData, clearApiDataCache, MAX_ENTRIES } = await import('../src/services/apiDataCache.js');
const { setProjectId } = await import('../src/services/project.js');

test('a request is answered from memory after it was loaded', () => {
  clearApiDataCache();
  assert.equal(cachedData('runs'), undefined);
  rememberData('runs', [1, 2]);
  assert.deepEqual(cachedData('runs'), [1, 2]);
});

test('a load function is a request of its own', () => {
  clearApiDataCache();
  const load = () => null;
  rememberData(load, { a: 1 });
  assert.deepEqual(cachedData(load), { a: 1 });
  assert.equal(cachedData(() => null), undefined);
});

test('another project never sees this project\'s data', () => {
  clearApiDataCache();
  setProjectId('p_one');
  rememberData('runs', [1]);
  setProjectId('p_two');
  assert.equal(cachedData('runs'), undefined);
  setProjectId('p_one');
  assert.deepEqual(cachedData('runs'), [1]);
  setProjectId('default');
});

test('only objects and lists are remembered, not the answer of a loader with nothing to load', () => {
  clearApiDataCache();
  for (const nothing of [null, undefined, 0, '', false]) rememberData('x', nothing);
  assert.equal(cachedData('x'), undefined);
});

test('the oldest entries go first once the cache is full', () => {
  clearApiDataCache();
  for (let i = 0; i < MAX_ENTRIES + 5; i += 1) rememberData(`k${i}`, { i });
  assert.equal(cachedData('k0'), undefined);
  assert.deepEqual(cachedData(`k${MAX_ENTRIES + 4}`), { i: MAX_ENTRIES + 4 });
});

test('clearing forgets everything', () => {
  rememberData('runs', [1]);
  const load = () => null;
  rememberData(load, [2]);
  clearApiDataCache();
  assert.equal(cachedData('runs'), undefined);
  assert.equal(cachedData(load), undefined);
});
