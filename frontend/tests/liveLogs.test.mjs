// The deployment Live logs panel's state: stream events folded into log lines (D26 §4).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const l = await import('../src/pages/Deployments/liveLogs.js');

const fold = (events) => events.reduce((state, [event, data]) => l.reduce(state, event, data), l.initialState());

test('the startup log comes first, then the servers output with their replica', () => {
  const state = fold([
    ['phase', { phase: 'startup', status: 'running' }],
    ['line', { source: 'startup', replica: null, at: '2026-12-22T07:00:00Z', level: 'info', text: 'Building image' }],
    ['phase', { phase: 'live', status: 'completed' }],
    ['line', { source: 'container', replica: 'r0', at: '2026-12-22T07:00:06Z', level: null, text: 'Uvicorn running' }],
  ]);
  assert.equal(state.phase, 'live');
  assert.equal(state.status, 'completed');
  assert.deepEqual(state.lines.map((x) => [x.line, x.node_id, x.level, x.message]), [
    [1, 'startup', 'info', 'Building image'],
    [2, 'r0', 'info', 'Uvicorn running'],
  ]);
});

test('container lines get a level from their text', () => {
  assert.equal(l.guessLevel('ERROR: model failed to load'), 'error');
  assert.equal(l.guessLevel('Traceback (most recent call last):'), 'error');
  assert.equal(l.guessLevel('WARNING: slow request'), 'warning');
  assert.equal(l.guessLevel('INFO: 200 OK'), 'info');
});

test('a notice is kept and unknown events change nothing', () => {
  const state = fold([['notice', { text: 'not applied' }], ['other', {}]]);
  assert.equal(state.notice, 'not applied');
  assert.equal(state.lines.length, 0);
});

test('only the last MAX_LINES lines are kept, numbered on', () => {
  let state = l.initialState();
  for (let i = 0; i < l.MAX_LINES + 3; i += 1) state = l.reduce(state, 'line', { source: 'container', replica: 'r0', text: `x${i}` });
  assert.equal(state.lines.length, l.MAX_LINES);
  assert.equal(state.lines[0].line, 4);
  assert.equal(state.next, l.MAX_LINES + 4);
});

test('lines filter by source and search, and sources list startup first', () => {
  const lines = [
    { line: 1, node_id: 'r1', message: 'GET /health' },
    { line: 2, node_id: 'startup', message: 'Building' },
    { line: 3, node_id: 'r0', message: 'POST /predict' },
  ];
  assert.deepEqual(l.sourcesOf(lines), ['startup', 'r0', 'r1']);
  assert.deepEqual(l.visibleLines(lines, 'r0', '').map((x) => x.line), [3]);
  assert.deepEqual(l.visibleLines(lines, '', 'get').map((x) => x.line), [1]);
  assert.equal(l.asText([{ timestamp: 't', node_id: 'r0', message: 'm' }]), 't\tr0\tm\n');
  assert.equal(l.asText([]), '');
});

test('the logs path escapes the id and follows', () => {
  assert.equal(l.logsPath('a/b'), '/deployment/deployments/a%2Fb/logs?tail=200&follow=true');
});
