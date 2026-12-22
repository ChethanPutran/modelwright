// The Builder's validation request and how the server's answer becomes Problems-tab entries (ISS-0538).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const v = await import('../src/utils/pipelineValidation.js');

const stage = (id, config = {}, jobId = null) => ({ id, type: 'release', name: `Release ${id}`, config, jobId });

test('the run document chains the stages in order and carries each job id', () => {
  const body = v.pipelineJsonOf([stage('a', { model_name: 'm' }, 'j1'), stage('b')]);
  assert.deepEqual(body.nodes.map((n) => [n.id, n.job_id, n.config]), [['a', 'j1', { model_name: 'm' }], ['b', null, {}]]);
  assert.deepEqual(body.edges, [{ source: 'a', target: 'b' }]);
});

test('a saved pipeline is validated as its document stands on the canvas, the Builder by its stages', () => {
  const document = { nodes: [{ id: 'r', type: 'release', settings: { model_name: 'TestModel' } }], edges: [] };
  assert.deepEqual(v.validationBody({ definition: { id: 'pl_1', name: 'ship', document }, pipeline: [stage('a')] }), { name: 'ship', document });
  assert.equal(v.validationBody({ pipeline: [stage('a')] }).nodes.length, 1);
});

test('each server problem becomes an error naming its step and setting', () => {
  const problems = v.validationProblems({
    valid: false,
    problems: [
      { step_id: 'a', step: 'Release', field: 'model_name', message: 'String should match pattern' },
      { step_id: null, step: null, field: null, message: 'Cycle detected: a -> b -> a' },
    ],
  });
  assert.deepEqual(problems.map((p) => [p.severity, p.stepId, p.message]), [
    ['error', 'a', 'Release: model_name: String should match pattern'],
    ['error', null, 'Cycle detected: a -> b -> a'],
  ]);
});

test('a valid answer has no problems; an answer with only errors still shows them', () => {
  assert.deepEqual(v.validationProblems({ valid: true, problems: [] }), []);
  assert.deepEqual(v.validationProblems({ valid: false, errors: ['bad'] }).map((p) => p.message), ['bad']);
  assert.deepEqual(v.validationProblems({ valid: false }).map((p) => p.message), ['The pipeline is invalid']);
});
