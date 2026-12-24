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

// ---- structure: visibility, search and unsaved changes per section ----------------------------------------------

const backend = {
  key: 'ORCHESTRATION_BACKEND', label: 'Run steps on', type: 'choice', editable: true, value: 'local', pending: null,
  options: [{ value: 'local', label: 'This machine' }, { value: 'shared_memory', label: 'Shared workers' }],
};
const redis = { key: 'REDIS_URL', label: 'Redis', type: 'text', value: 'redis://x', visible_when: { ORCHESTRATION_BACKEND: ['shared_memory'] } };
const preempt = { key: 'COMPUTE_PREEMPTION', label: 'Preempt', type: 'boolean', editable: true, value: false };
const grace = { key: 'GRACE', label: 'Grace', type: 'number', value: 30, visible_when: { COMPUTE_PREEMPTION: [true] } };
const byKey = Object.fromEntries([backend, redis, preempt, grace].map((f) => [f.key, f]));

test('a field shows only while its controlling setting has a listed value, edits included', () => {
  assert.equal(m.isVisible(redis, byKey, {}), false);
  assert.equal(m.isVisible(redis, byKey, { ORCHESTRATION_BACKEND: 'shared_memory' }), true);  // follows the edit
  assert.equal(m.isVisible(redis, { ...byKey, ORCHESTRATION_BACKEND: { ...backend, pending: 'shared_memory' } }, {}), true);
  assert.equal(m.isVisible(grace, byKey, { COMPUTE_PREEMPTION: true }), true);
  assert.equal(m.isVisible(backend, byKey, {}), true);  // no rule
  assert.equal(m.isVisible({ ...redis, visible_when: { MISSING: ['x'] } }, byKey, {}), true);  // unknown control
  assert.equal(m.visibilityNote(redis, byKey), 'Used when Run steps on is Shared workers.');
  assert.equal(m.visibilityNote(grace, byKey), 'Used when Preempt is on.');
});

const sections = [
  { id: 'execution', label: 'Execution', groups: [{ title: 'Where steps run', fields: [backend, redis] }] },
  { id: 'storage', label: 'Storage', groups: [{ title: 'Artifact store', fields: [{ key: 'S3_BUCKET', label: 'S3 bucket', help: '' }] }] },
];

test('search matches every word across label, variable, help and group, in catalog order', () => {
  assert.deepEqual(m.searchSettings(sections, '  '), []);
  const hits = m.searchSettings(sections, 'redis');
  assert.equal(hits.length, 1);
  assert.equal(hits[0].section.id, 'execution');
  assert.deepEqual(hits[0].fields.map((f) => f.key), ['REDIS_URL']);
  assert.deepEqual(m.searchSettings(sections, 'artifact bucket')[0].fields.map((f) => f.key), ['S3_BUCKET']);
  assert.deepEqual(m.searchSettings(sections, 's3_bucket')[0].fields.map((f) => f.key), ['S3_BUCKET']);  // by variable
});

test('sections with unsaved changes are named', () => {
  assert.deepEqual([...m.sectionsWithChanges(sections, { ORCHESTRATION_BACKEND: 'shared_memory' })], ['execution']);
  assert.deepEqual([...m.sectionsWithChanges(sections, {})], []);
});

test('advanced fields fold unless the group is open or the field is being changed or waits for a restart', () => {
  const fs = [
    { key: 'A', advanced: false },
    { key: 'B', advanced: true },
    { key: 'C', advanced: true, pending: 3 },
    { key: 'D', advanced: true },
  ];
  const keys = (list) => list.map((f) => f.key);
  const closed = m.splitAdvanced(fs, { drafts: { D: 1 } });
  assert.deepEqual([keys(closed.shown), keys(closed.folded)], [['A', 'C', 'D'], ['B']]);
  assert.deepEqual(keys(m.splitAdvanced(fs, { errors: { B: 'bad' } }).folded), ['D']);
  assert.deepEqual(keys(m.splitAdvanced(fs, { open: true }).shown), ['A', 'B', 'C', 'D']);
});

test('saved values waiting for a restart are listed with their section', () => {
  const sections = [
    { id: 's1', groups: [{ fields: [{ key: 'A', pending: null }, { key: 'B', pending: 'x' }] }] },
    { id: 's2', groups: [{ fields: [{ key: 'C', pending: false }] }] },
  ];
  assert.deepEqual(m.waitingForRestart(sections).map((w) => `${w.section.id}/${w.field.key}`), ['s1/B', 's2/C']);
});
