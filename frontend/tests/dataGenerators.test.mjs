// The generator editor's pure helpers (D25 §9.8).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const doc = await import('../src/pages/DataGenerators/generatorDocument.js');

const KINDS = [
  { id: 'tabular.classification', modality: 'tabular', available: true },
  { id: 'tabular.ctgan', modality: 'tabular', available: false },
  { id: 'text.llm', modality: 'text', available: false },
];
const VERIFIERS = [
  { id: 'validity', modalities: ['tabular', 'text'], fields: [{ key: 'drop_missing', default: true }] },
  { id: 'balance', modalities: ['tabular'], fields: [{ key: 'label_column', default: 'label' }] },
];

test('modalities group the kinds and know which have an available kind', () => {
  const found = doc.modalitiesOf(KINDS);
  assert.deepEqual(found.map((m) => [m.id, m.kinds.length, m.available]), [['tabular', 2, true], ['text', 1, false]]);
  assert.equal(found[0].label, 'Tabular');
});

test('the verifier chain adds with defaults, moves and removes', () => {
  let chain = doc.addVerifier([], VERIFIERS[0]);
  assert.deepEqual(chain, [{ id: 'validity', settings: { drop_missing: true } }]);
  assert.deepEqual(doc.addableVerifiers(VERIFIERS, 'tabular', chain).map((v) => v.id), ['balance']);
  assert.deepEqual(doc.addableVerifiers(VERIFIERS, 'text', chain), []);
  chain = doc.addVerifier(chain, VERIFIERS[1]);
  assert.deepEqual(doc.moveVerifier(chain, 1, -1).map((s) => s.id), ['balance', 'validity']);
  assert.equal(doc.moveVerifier(chain, 0, -1), chain);
  assert.deepEqual(doc.removeVerifier(chain, 0).map((s) => s.id), ['balance']);
});

test('dirty check, funnel text and field errors', () => {
  const saved = { name: 'a', document: { seed: 1 } };
  assert.equal(doc.isDirty(saved, { name: 'a', document: { seed: 1 } }), false);
  assert.equal(doc.isDirty(saved, { name: 'a', document: { seed: 2 } }), true);
  assert.equal(doc.funnelText({ generated: 20, kept: 18, dropped: { 'dedup:duplicate': 2 } }), 'Generated 20 → kept 18 · dropped dedup:duplicate 2');
  assert.deepEqual(doc.fieldError({ detail: { message: 'bad', field: 'settings.x' } }), { field: 'settings.x', message: 'bad' });
  assert.equal(doc.fieldError({ detail: 'nope' }), null);
});

test('cost, model-call summary and resource options', () => {
  assert.equal(doc.costText(0.01234), '$0.0123');
  assert.equal(doc.costText(12.5), '$12.50');
  assert.equal(doc.costText(undefined), '');
  assert.equal(doc.generationText(null), '');
  const text = doc.generationText({ requests: 3, cached: 1, input_tokens: 1200, output_tokens: 800, cost: 0.02, stopped: 'cost_cap' });
  assert.match(text, /^3 requests \(\+1 cached\)/);
  assert.match(text, /1,200 tokens in, 800 out/);
  assert.match(text, /stopped at the cost cap/);
  assert.equal(doc.resourceOptions({ optionsFrom: 'other' }, []), null);
  assert.deepEqual(doc.resourceOptions({ optionsFrom: 'datasets' }, [{ id: 'd1', name: 'reviews', version: 'v2' }]), [{ value: 'd1', label: 'reviews v2' }]);
});
