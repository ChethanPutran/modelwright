// The Workers editor's plan rules (D23 §4.3), the same the backend enforces.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const m = await import('../src/pages/Compute/workersModel.js');

const node = { id: 'lab-box-1', allow_gpu_sharing: false, gpus: [{ index: 0 }, { index: 1 }] };
const unit = (name, gpus, extra = {}) => ({ ...m.editableUnit({ name, gpus }), ...extra });

test('the auto layout is one unit per GPU plus a CPU unit, and it is valid', () => {
  const units = m.autoLayout(node.gpus);
  assert.deepEqual(units.map((u) => [u.name, u.gpus, u.pools]), [['gpu0', [0], ['gpu']], ['gpu1', [1], ['gpu']], ['cpu0', [], ['cpu']]]);
  assert.deepEqual(m.planProblems(node, units), []);
  assert.equal(m.nextName(units), 'w0');
});

test('shared GPUs need the switch and shares of at most 1; unknown GPUs and repeats are reported', () => {
  const problems = m.planProblems(node, [unit('a', [0]), unit('b', [0, 5]), unit('b', [])]);
  assert.ok(problems.some((p) => p.includes('GPU 0 is used by a, b; turn on GPU sharing')));
  assert.ok(problems.some((p) => p.includes('uses GPU 5')));
  assert.ok(problems.some((p) => p.includes('unit b is listed twice')));

  const sharing = { ...node, allow_gpu_sharing: true };
  assert.deepEqual(m.planProblems(sharing, [unit('a', [0], { gpu_memory_fraction: 0.5 }), unit('b', [0], { gpu_memory_fraction: '0.5' })]), []);
  assert.ok(m.planProblems(sharing, [unit('a', [0], { gpu_memory_fraction: 0.7 }), unit('b', [0], { gpu_memory_fraction: 0.5 })])[0].includes('summing to 1.2'));
  // A stopped unit does not count against the GPU.
  assert.deepEqual(m.planProblems(node, [unit('a', [0]), unit('b', [0], { desired: 'stopped' })]), []);
});

test('bad names and values are reported; specs carry numbers and known pools in order', () => {
  const problems = m.planProblems(node, [unit('bad name', []), unit('c', [], { memory_gb: '0', gpu_memory_fraction: 2 })]);
  assert.equal(problems.length, 3);
  const [spec] = m.unitSpecs([unit('w0', [1, 0], { pools: ['cpu', 'gpu'], memory_gb: '16', rate: '' })]);
  assert.deepEqual(spec.gpus, [0, 1]);
  assert.deepEqual(spec.pools, ['gpu', 'cpu']);
  assert.equal(spec.memory_gb, 16);
  assert.equal(spec.rate, null);
  assert.deepEqual(spec.project_ids, []);
  const [reserved] = m.unitSpecs([unit('w1', [], { project_ids: ['a', 'a', ''] })]);
  assert.deepEqual(reserved.project_ids, ['a']);
  assert.equal(spec.environment, 'base');
  assert.equal(m.unitSpecs([unit('w2', [], { environment: ' spark ' })])[0].environment, 'spark');
  assert.equal(m.planProblems(node, [unit('w3', [], { environment: 'bad env' })]).length, 1);
});
