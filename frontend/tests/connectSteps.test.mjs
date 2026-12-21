// Drawing arrows on the pipeline canvas: which are allowed, and the sentence when one is not.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { planConnection } = await import('../src/pages/Dashboard/components/builder/connect.js');

const defs = [
  { id: 'collect', produces: [{ kind: 'raw_data', key: 'output_path' }], fields: [] },
  { id: 'prep', produces: [{ kind: 'clean_data', key: 'output_path' }], fields: [{ key: 'input_path', type: 'artifact', accept: ['raw_data'] }] },
  { id: 'train', produces: [{ kind: 'model', key: 'model_path' }], fields: [
    { key: 'dataset_path', type: 'artifact', accept: ['clean_data', 'raw_data'] },
    { key: 'tokenizer_path', type: 'artifact', accept: ['tokenizer'] }] },
  { id: 'deploy', produces: [{ kind: 'endpoint', key: 'endpoint' }], fields: [{ key: 'model_path', type: 'artifact', accept: ['model'] }] },
];
const stages = [
  { id: 'c', type: 'collect', name: 'Collect', config: {} },
  { id: 'p', type: 'prep', name: 'Preprocess', config: {} },
  { id: 't', type: 'train', name: 'Train', config: {} },
  { id: 'd', type: 'deploy', name: 'Deploy', config: {} },
];
const plan = (source, target, edges = []) => planConnection({ source, target, stages, edges, defs });

test('an arrow between compatible steps names the input it fills', () => {
  const ok = plan('c', 'p');
  assert.equal(ok.ok, true);
  assert.equal(ok.field.key, 'input_path');
  assert.equal(ok.value, '@stage:c:raw_data');
  assert.equal(plan('p', 't').field.key, 'dataset_path'); // clean data fits a training dataset
});

test('an input that nothing feeds yet is preferred', () => {
  const withData = [{ ...stages[2], config: { dataset_path: '@stage:c:raw_data' } }];
  const r = planConnection({ source: 'p', target: 't', stages: [stages[0], stages[1], ...withData], edges: [], defs });
  assert.equal(r.ok, true);
});

test('a refused arrow says why', () => {
  assert.match(plan('c', 'c').message, /cannot feed itself/);
  assert.match(plan('c', 'p', [{ source: 'c', target: 'p' }]).message, /already feeds/);
  assert.match(plan('t', 'c', [{ source: 'c', target: 't' }]).message, /loop/);
  assert.match(plan('c', 'c2').message, /canvas/);
  assert.match(plan('d', 'p').message, /Deploy produces endpoint, but Preprocess needs data/);
  assert.match(plan('t', 'c').message, /takes no input/);
  assert.match(plan('c', 'd').message, /needs model/);
});

test('a saved pipeline copied into the builder keeps its arrows as the inputs they feed', async () => {
  const { wireSavedEdges } = await import('../src/pages/Dashboard/components/builder/connect.js');
  const withLiteral = stages.map((s) => (s.id === 'd' ? { ...s, config: { model_path: '/models/m' } } : s));
  const { stages: wired, skipped } = wireSavedEdges(withLiteral,
    [{ source: 'c', target: 'p' }, { source: 'p', target: 't' }, { source: 't', target: 'd' }], defs);
  assert.equal(wired.find((s) => s.id === 'p').config.input_path, '@stage:c:raw_data');
  assert.equal(wired.find((s) => s.id === 't').config.dataset_path, '@stage:p:clean_data');
  // an input the step already sets is kept, and the arrow is reported as not kept
  assert.equal(wired.find((s) => s.id === 'd').config.model_path, '/models/m');
  assert.deepEqual(skipped, [{ source: 't', target: 'd' }]);
  // the stages passed in are not changed
  assert.deepEqual(stages.find((s) => s.id === 'p').config, {});
  // a reference already in place counts as the arrow
  const again = wireSavedEdges(wired, [{ source: 'c', target: 'p' }], defs);
  assert.deepEqual(again.skipped, []);
});

test('an evaluation may precede a step it hands no data: the arrow only orders them (its run_if reads the criteria)', () => {
  const gateDefs = [...defs, { id: 'eval', gatesLaterSteps: true, produces: [{ kind: 'report', key: 'report_path' }], fields: [{ key: 'model_path', type: 'artifact', accept: ['model'] }] }];
  const gateStages = [...stages, { id: 'e', type: 'eval', name: 'Evaluate', config: {} }];
  const result = planConnection({ source: 'e', target: 'd', stages: gateStages, edges: [], defs: gateDefs });
  assert.deepEqual(result, { ok: true, field: null, value: null, orderOnly: true });
  // A step that is not a gate still needs an input of its kind.
  assert.equal(planConnection({ source: 'd', target: 'e', stages: gateStages, edges: [], defs: gateDefs }).ok, false);
});

test('a saved order-only arrow copied into the builder is reported as not kept, not a crash', async () => {
  const { wireSavedEdges } = await import('../src/pages/Dashboard/components/builder/connect.js');
  const gateDefs = [...defs, { id: 'eval', gatesLaterSteps: true, produces: [{ kind: 'report', key: 'report_path' }], fields: [{ key: 'model_path', type: 'artifact', accept: ['model'] }] }];
  const gateStages = [...stages, { id: 'e', type: 'eval', name: 'Evaluate', config: {} }];
  const { skipped } = wireSavedEdges(gateStages, [{ source: 'e', target: 'd' }], gateDefs);
  assert.deepEqual(skipped, [{ source: 'e', target: 'd' }]);
});
