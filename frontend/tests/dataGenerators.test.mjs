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

test('utility bars, verdict and row summaries', () => {
  const utility = {
    metric: 'macro_f1',
    models: {
      synthetic: { train_rows: 800, macro_f1: 0.8 },
      real: { train_rows: 700, macro_f1: 0.85 },
      real_plus_synthetic: { train_rows: 1500, macro_f1: 0.9 },
    },
  };
  assert.deepEqual(doc.utilityBars(utility).map((b) => [b.key, b.display]), [['synthetic', '0.800'], ['real', '0.850'], ['real_plus_synthetic', '0.900']]);
  assert.match(doc.utilityVerdict(utility), /94% of the real-only score; adding them to the real rows raises it by 0\.050/);
  assert.match(doc.utilityVerdict({ metric: 'r2', models: { synthetic: { error: 'too few rows' }, real: { r2: 0.9 } } }), /could not be trained/);
  assert.deepEqual(doc.utilityBars(null), []);
  assert.equal(doc.percentText(0.964), '96%');
  assert.equal(doc.percentText(null), '');
  assert.equal(doc.rowSummary({ a: 1, b: null, c: 'x' }), 'a: 1 · b: — · c: x');
  assert.ok(doc.rowSummary({ text: 'y'.repeat(500) }).length <= 160);
});

test('the generation summary covers a fit to a table and model calls', () => {
  const fitted = { method: 'tvae', train_rows: 5000, columns: ['x', 'y', 'plan'], epochs: 30, loss: 3.3, device: 'cpu', skipped: { id: 'id' } };
  assert.equal(doc.fittedText(fitted), 'TVAE fitted on 5,000 rows, 3 columns · 30 epochs, loss 3.3 · skipped id (ids or free text)');
  assert.equal(doc.generationText({ fitted }), doc.fittedText(fitted));
  assert.equal(doc.fittedText({ method: 'gaussian_copula', train_rows: 10, columns: ['a'], device: 'cuda', skipped: {} }), 'Gaussian copula fitted on 10 rows, 1 columns');
  assert.match(doc.generationText({ requests: 2, input_tokens: 10, output_tokens: 5, cost: 0.5 }), /^2 requests · 10 tokens in, 5 out · \$0\.5000$/);
  assert.equal(doc.generationText(null), '');
});

test('two runs compare per model, and only when scored on the same data', () => {
  const run = (real, synthetic, extra = {}) => ({ metric: 'f1', dataset_id: 'ds1', target: 'y', models: { real: { f1: real }, synthetic: { f1: synthetic } }, ...extra });
  const same = doc.compareUtility(run(0.8, 0.5), run(0.8, 0.62));
  assert.equal(same.comparable, true);
  assert.deepEqual(same.rows.map((r) => r.key), ['synthetic', 'real']);
  assert.ok(Math.abs(same.rows[0].change - 0.12) < 1e-9);
  assert.equal(doc.compareUtility(run(0.8, 0.5), run(0.8, 0.5, { target: 'z' })).comparable, false);
  assert.equal(doc.compareUtility(null, run(0.8, 0.5)).comparable, false);
  assert.deepEqual([doc.changeText(0.1234), doc.changeText(-0.004), doc.changeText(0.0001), doc.changeText(null)], ['+0.123', '-0.004', '0.000', 'n/a']);
});

test('the editor says how many rows are excluded', () => {
  assert.equal(doc.exclusionText(0), '');
  assert.equal(doc.exclusionText(1), '1 row excluded');
  assert.equal(doc.exclusionText(1200), '1,200 rows excluded');
});

test('text fidelity notes use the held-out real texts as the yardstick', () => {
  const metrics = { generated: { median: 0.8, near_copies: 0.3 }, lengths: { generated: { mean_words: 12 }, real: { mean_words: 14 } } };
  const notes = doc.textFidelityNotes(metrics, { median: 0.5, near_copies: 0.02 });
  assert.match(notes[0], /0\.50 similar.*2% near copies.*0\.80 \(30%\)/);
  assert.match(notes[1], /closer to the real ones/);
  assert.match(notes[2], /12 words on average \(real 14\)/);
  assert.deepEqual(doc.textFidelityNotes(null, null), []);
});
