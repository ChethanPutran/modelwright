// The one-time move of browser state from the pre-rename `llmPlatform.*` keys to `modelwright.*`.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { migrateLegacyKeys } from '../src/services/legacyStorage.js';

const memoryStorage = (entries) => {
  const data = new Map(Object.entries(entries));
  return {
    get length() {
      return data.size;
    },
    key: (i) => [...data.keys()][i] ?? null,
    getItem: (k) => data.get(k) ?? null,
    setItem: (k, v) => data.set(k, String(v)),
    removeItem: (k) => data.delete(k),
    entries: () => Object.fromEntries(data),
  };
};

test('saved llmPlatform keys move to modelwright keys and other keys stay', () => {
  const storage = memoryStorage({ 'llmPlatform.auth.token': 'tok', 'llmPlatform.p:demo.builder': '{"a":1}', other: 'x' });

  assert.equal(migrateLegacyKeys(storage), 2);

  assert.deepEqual(storage.entries(), { other: 'x', 'modelwright.auth.token': 'tok', 'modelwright.p:demo.builder': '{"a":1}' });
});

test('a value already saved under the new key is kept', () => {
  const storage = memoryStorage({ 'llmPlatform.project': 'old', 'modelwright.project': 'new' });

  migrateLegacyKeys(storage);

  assert.deepEqual(storage.entries(), { 'modelwright.project': 'new' });
});

test('a second run and a missing storage change nothing', () => {
  const storage = memoryStorage({ 'modelwright.project': 'p' });

  assert.equal(migrateLegacyKeys(storage), 0);
  assert.equal(migrateLegacyKeys(undefined), 0);
  assert.deepEqual(storage.entries(), { 'modelwright.project': 'p' });
});
