import assert from 'node:assert/strict';
import { test } from 'node:test';

const { isTypedPath, SERVER_PATH } = await import('../src/utils/serverPath.js');
const ctx = {
  artifacts: [{ value: '@stage:train:model' }],
  datasets: [{ path: '/app/var/data/uploads/d1' }],
};

test('empty values and stage references are not typed paths', () => {
  assert.equal(isTypedPath('', ctx), false);
  assert.equal(isTypedPath(undefined, ctx), false);
  assert.equal(isTypedPath('@stage:train:model', ctx), false);
  assert.equal(isTypedPath('@stage:gone:model', ctx), false);
});

test('an uploaded dataset path is not a typed path', () => {
  assert.equal(isTypedPath('/app/var/data/uploads/d1', ctx), false);
});

test('any other path, and the sentinel, are typed paths', () => {
  assert.equal(isTypedPath('/app/var/models/gpu-proof-vlm', ctx), true);
  assert.equal(isTypedPath(SERVER_PATH, ctx), true);
});
