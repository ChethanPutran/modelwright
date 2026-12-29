// Active Jobs counts what the lists hold: pipeline runs and background jobs (ISS-0670).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { statusCounts } = await import('../src/utils/jobCounts.js');

test('unfinished, completed and failed are counted; stopped ones are none of these', () => {
  const items = ['completed', 'completed', 'failed', 'running', 'paused', 'cancelled'].map((status) => ({ status }));
  assert.deepEqual(statusCounts(items), { running: 2, completed: 2, failed: 1 });
  assert.deepEqual(statusCounts(undefined), { running: 0, completed: 0, failed: 0 });
});
