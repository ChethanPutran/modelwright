// Which stage settings a form that starts one job shows (ISS-0677).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { jobFields, shownValues } = await import('../src/components/ui/catalogFields.js');

const FIELDS = [
  { key: 'model_path' }, { key: 'top_k', modelKinds: ['graph'] }, { key: 'temperature', modelKinds: ['language_model', 'vlm'] },
  { key: 'run_if', pipelineOnly: true },
];
const ARTIFACTS = [{ uri: '/m/table', model_kind: 'graph' }, { uri: '/m/text', model_kind: 'language_model' }, { uri: '/m/old' }];
const keys = (model) => jobFields(FIELDS, model, ARTIFACTS).map((f) => f.key);

test('settings of a model kind wait for a model', () => {
  assert.deepEqual(keys(''), ['model_path']);
  assert.deepEqual(keys(undefined), ['model_path']);
});

test('a chosen model shows its own settings', () => {
  assert.deepEqual(keys('/m/table'), ['model_path', 'top_k']);
  assert.deepEqual(keys('/m/text'), ['model_path', 'temperature']);
});

test('a model of unknown kind shows every setting, but none of a pipeline step', () => {
  for (const m of ['hf://owner/name', '/m/old']) assert.deepEqual(keys(m), ['model_path', 'top_k', 'temperature']);
});

test('a help text about the step before is replaced', () => {
  const [f] = jobFields([{ key: 'model_path', helperText: 'Empty = previous step', jobHelperText: 'A model' }], '', []);
  assert.equal(f.helperText, 'A model');
});

test('only shown settings are sent', () => {
  assert.deepEqual(shownValues([{ key: 'a' }, { name: 'b' }], { a: 1, c: 3 }), { a: 1 });
});
