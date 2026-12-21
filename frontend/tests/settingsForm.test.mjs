// The Settings form helpers: edited values to send and backend validation errors by field.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const m = await import('../src/pages/Settings/settingsForm.js');

const fields = [
  { key: 'PIPELINE_WORKERS', editable: true, value: 4 },
  { key: 'MAX_UPLOAD_MB', editable: true, value: 1024 },
  { key: 'REDIS_URL', editable: false, value: 'redis://x' },
];

test('only edited editable values that changed are sent, as numbers', () => {
  assert.deepEqual(m.changedValues(fields, {}), {});
  assert.deepEqual(m.changedValues(fields, { PIPELINE_WORKERS: '4', MAX_UPLOAD_MB: ' 2048 ' }), { MAX_UPLOAD_MB: 2048 });
  assert.deepEqual(m.changedValues(fields, { REDIS_URL: 'redis://y' }), {});
});

test('text that is not a number is sent as typed, so the backend names the error', () => {
  assert.deepEqual(m.changedValues(fields, { PIPELINE_WORKERS: 'many' }), { PIPELINE_WORKERS: 'many' });
});

test('422 details are keyed by field; other errors go under the empty key', () => {
  const err = { detail: [
    { loc: ['body', 'MAX_UPLOAD_MB'], msg: 'Input should be greater than or equal to 1' },
    { loc: ['body'], msg: 'Give at least one setting to change' },
  ] };
  assert.deepEqual(m.fieldErrors(err), {
    MAX_UPLOAD_MB: 'Input should be greater than or equal to 1',
    '': 'Give at least one setting to change',
  });
  assert.deepEqual(m.fieldErrors({ detail: 'Your role (viewer) does not allow this (admin)' }), {
    '': 'Your role (viewer) does not allow this (admin)',
  });
});

test('booleans and choices are sent as values; a choice waiting for a restart counts as chosen', () => {
  const more = [
    { key: 'COMPUTE_IDLE_GPU_TAKES_CPU', type: 'boolean', editable: true, value: true },
    { key: 'ORCHESTRATION_BACKEND', type: 'choice', editable: true, value: 'local', pending: 'shared_memory' },
  ];
  assert.deepEqual(m.changedValues(more, { COMPUTE_IDLE_GPU_TAKES_CPU: false }), { COMPUTE_IDLE_GPU_TAKES_CPU: false });
  assert.deepEqual(m.changedValues(more, { COMPUTE_IDLE_GPU_TAKES_CPU: true }), {});
  assert.deepEqual(m.changedValues(more, { ORCHESTRATION_BACKEND: 'shared_memory' }), {});
  assert.deepEqual(m.changedValues(more, { ORCHESTRATION_BACKEND: 'local' }), { ORCHESTRATION_BACKEND: 'local' });
});
