import assert from 'node:assert/strict';
import { test } from 'node:test';
import { inputLabels } from '../src/pages/DataPipelines/inputOrder.js';

const SPECS = [
  { id: 'table_file', category: 'source' },
  { id: 'join', category: 'transform', ordered_inputs: true },
  { id: 'combine', category: 'transform' },
];
const node = (id, step) => ({ id, step });

test('the edges into a join are labelled in the order they were drawn', () => {
  const document = {
    nodes: [node('people', 'table_file'), node('cities', 'table_file'), node('j', 'join'), node('all', 'combine')],
    edges: [
      { source: 'cities', target: 'j' },
      { source: 'people', target: 'all' },
      { source: 'people', target: 'j' },
      { source: 'cities', target: 'j' }, // a repeat of the first
      { source: 'cities', target: 'all' },
    ],
  };
  assert.deepEqual([...inputLabels(document, SPECS)], [
    ['cities->j', 'first input'],
    ['people->j', 'second input'],
  ]);
});

test('a third input is numbered and other steps get no labels', () => {
  const document = {
    nodes: [node('a', 'table_file'), node('b', 'table_file'), node('c', 'table_file'), node('j', 'join')],
    edges: ['a', 'b', 'c'].map((s) => ({ source: s, target: 'j' })),
  };
  assert.equal(inputLabels(document, SPECS).get('c->j'), 'input 3');
  assert.equal(inputLabels({ nodes: [], edges: [] }, SPECS).size, 0);
  assert.equal(inputLabels(null, SPECS).size, 0);
});
