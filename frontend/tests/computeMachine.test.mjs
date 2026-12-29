// The machine page's wording and links (D28).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const m = await import('../src/pages/Compute/machineModel.js');
const { objectPath } = await import('../src/navigation/objectRoutes.js');

test('a machine, a unit of it and an ObjectRef open the machine page', () => {
  assert.equal(m.machinePath('lab-2'), '/compute/machines/lab-2');
  assert.equal(m.machinePath('lab-2/gpu0'), '/compute/machines/lab-2');
  assert.equal(objectPath({ kind: 'machine', id: 'a b' }), '/compute/machines/a%20b');
  assert.equal(m.machineOfUnit('lab-2/gpu0'), 'lab-2');
  assert.equal(m.machineOfUnit(null), null);
});

test('a step that spans machines says which rank runs here', () => {
  const gang = { placed_units: ['a/gpu0', 'lab-2/gpu0', 'c/gpu0'] };
  assert.equal(m.rankText(gang, 'lab-2'), 'rank 2 of 3');
  assert.equal(m.rankText({ placed_units: [] }, 'lab-2'), null);
  assert.equal(m.rankText(gang, 'elsewhere'), null);
});

test('a failed step opens its failure page, others their run', () => {
  assert.equal(m.stepPath({ status: 'failed', execution_id: 'e1' }), '/runs/e1/failure');
  assert.equal(m.stepPath({ status: 'completed', execution_id: 'e1', node_id: 'train 1' }), '/dashboard?tab=runs&run=e1&step=train%201');
});

test('counts read as succeeded and failed, leaving out empty ones', () => {
  assert.equal(m.countsText({ completed: 62, failed: 3, cancelled: 0 }), '62 succeeded · 3 failed');
  assert.equal(m.countsText({}), '');
});

test('the history query starts its window that many hours ago and carries the cursor', () => {
  const now = Date.parse('2026-12-29T12:00:00Z');
  assert.deepEqual(m.historyQuery('failed', '24', null, now), { status: 'failed', since: '2026-12-28T12:00:00.000Z' });
  assert.equal(m.historyQuery('all', '168', 'abc', now).cursor, 'abc');
});

test('drain all names the planned units that can still drain; worker text says what they use', () => {
  const workers = [
    { unit: 'gpu0', actions: ['restart', 'stop_now', 'drain'], gpus: [0], pools: ['gpu'] },
    { unit: 'cpu0', actions: ['start'], gpus: [], pools: ['cpu'] },
    { unit: null, actions: [], gpus: [], pools: [] },
  ];
  assert.deepEqual(m.drainable(workers).map((w) => w.unit), ['gpu0']);
  assert.equal(m.usesText(workers[0]), 'GPU 0 · gpu');
  assert.equal(m.usesText(workers[2]), '—');
  assert.equal(m.workerDetail({ pid: 7, restarts: 2, last_exit_code: 1, message: 'exited' }), 'pid 7 · 2 restarts · last exit 1 · exited');
  assert.equal(m.workerDetail({ pid: null, restarts: 0, last_exit_code: null, message: '' }), '');
});

test('hardware reads as GPUs, CPUs and memory', () => {
  assert.equal(m.hardwareText({ cpu_count: 64, memory_gb: 512, gpus: [{ name: 'A100 80GB' }, { name: 'A100 80GB' }] }), '2× A100 80GB · 64 CPU · 512 GB');
  assert.equal(m.hardwareText({ cpu_count: 8, memory_gb: 16, gpus: [] }), 'CPU only · 8 CPU · 16 GB');
});

test('the compute screen sums up each machine in one line', () => {
  const ago = () => '5 min ago';
  assert.equal(m.machineSummary({ status: 'online', worker_count: 1, active_steps: 2 }, ago), '1 worker · 2 running');
  assert.equal(m.machineSummary({ status: 'lost', worker_count: 0, active_steps: 0 }, ago), '0 workers · 0 running · last heard 5 min ago');
});

test('the note under a worker log says how much is shown and who read it', () => {
  const size = (n) => `${n / 1024} KB`;
  const time = () => '18:42';
  const tail = { text: 'a\nb', truncated: true, size_bytes: 2048, source: 'agent', read_at: 'x' };
  assert.equal(m.logNote(tail, size, time), "last 2 lines of 2 KB · read 18:42 by the machine's agent · secrets hidden");
  assert.equal(m.logNote({ ...tail, truncated: false, source: 'api' }, size, time), "2 lines, the whole log · read 18:42 from the API's own log · secrets hidden");
});
