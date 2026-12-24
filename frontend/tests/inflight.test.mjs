// Identical reads at the same moment share one call; a later one starts again.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { shareInflight } = await import('../src/services/inflight.js');

test('two asks at once make one call and get the same answer', async () => {
  const calls = new Map();
  let started = 0;
  const start = () => { started += 1; return new Promise((resolve) => setTimeout(() => resolve({ n: started }), 5)); };
  const [a, b] = await Promise.all([shareInflight(calls, 'me', start), shareInflight(calls, 'me', start)]);
  assert.equal(started, 1);
  assert.equal(a, b);
});

test('different requests do not share', async () => {
  const calls = new Map();
  let started = 0;
  const start = () => { started += 1; return Promise.resolve(started); };
  await Promise.all([shareInflight(calls, 'a', start), shareInflight(calls, 'b', start)]);
  assert.equal(started, 2);
});

test('an ask after the answer starts a new call, also after a failure', async () => {
  const calls = new Map();
  let started = 0;
  await shareInflight(calls, 'x', () => { started += 1; return Promise.resolve(1); });
  await shareInflight(calls, 'x', () => { started += 1; return Promise.reject(new Error('down')); }).catch(() => {});
  await shareInflight(calls, 'x', () => { started += 1; return Promise.resolve(3); });
  assert.equal(started, 3);
  assert.equal(calls.size, 0);
});
