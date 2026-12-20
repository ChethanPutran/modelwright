import assert from 'node:assert/strict';
import { test } from 'node:test';
import { applies, initialValues, missingRequired, toBody } from '../src/components/ui/formValues.js';

const FIELDS = [
  { key: 'name', label: 'Name', type: 'text', required: true },
  { key: 'objective.metric', label: 'Objective', type: 'select', default: 'val_loss', required: true },
  { key: 'objective.direction', label: 'Direction', type: 'select', default: 'minimize', required: true },
  { key: 'description', label: 'Description', type: 'text' },
  {
    key: 'search_space', label: 'Search space', type: 'rows', required: true,
    item_fields: [{ key: 'key', label: 'Setting', type: 'select', required: true }, { key: 'low', label: 'Low', type: 'number' }],
  },
];

test('the form starts from the field defaults', () => {
  assert.deepEqual(initialValues(FIELDS), { 'objective.metric': 'val_loss', 'objective.direction': 'minimize' });
});

test('required fields and the required fields of each row are reported', () => {
  assert.deepEqual(missingRequired(FIELDS, { ...initialValues(FIELDS), search_space: [{ low: 1 }] }), ['Name', 'Search space 1: Setting']);
  assert.deepEqual(missingRequired(FIELDS, { name: 'n', 'objective.metric': 'm', 'objective.direction': 'd', search_space: [{ key: 'lr' }] }), []);
});

test('the body nests dotted keys and leaves empty optional values out', () => {
  const body = toBody(FIELDS, { ...initialValues(FIELDS), name: 'n', description: '', search_space: [{ key: 'lr', low: '' }] });
  assert.deepEqual(body, { name: 'n', objective: { metric: 'val_loss', direction: 'minimize' }, search_space: [{ key: 'lr' }] });
});

test('a field with show_when applies only while its condition holds; hidden, it is not required but still sent', () => {
  const fields = [
    { key: 'pruner.kind', label: 'Pruner', type: 'select', default: 'none', required: true },
    { key: 'pruner.warmup_epochs', label: 'Warm-up', type: 'number', default: 4, required: true, show_when: { 'pruner.kind': ['median'] } },
  ];
  assert.equal(applies(fields[1], { 'pruner.kind': 'none' }), false);
  assert.equal(applies(fields[1], { 'pruner.kind': 'median' }), true);
  assert.deepEqual(missingRequired(fields, { 'pruner.kind': 'none' }), []);
  assert.deepEqual(toBody(fields, initialValues(fields)), { pruner: { kind: 'none', warmup_epochs: 4 } });
});
