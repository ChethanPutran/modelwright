import assert from 'node:assert/strict';
import { test } from 'node:test';
import { connectionProblem, fits, streamKinds } from '../src/pages/DataPipelines/modalities.js';

const SPECS = [
  { id: 'image_folder', category: 'source', modalities: ['image'] },
  { id: 'table_file', category: 'source', modalities: ['tabular', 'text'] },
  { id: 'generator', category: 'source', modalities: [] },
  { id: 'center_crop', category: 'transform', modalities: ['image'] },
  { id: 'filter_rows', category: 'transform', modalities: [] },
  { id: 'combine', category: 'transform', modalities: [] },
];
const node = (id, step) => ({ id, step, title: id });
const DOC = {
  nodes: [node('img', 'image_folder'), node('rows', 'table_file'), node('gen', 'generator'), node('crop', 'center_crop'),
    node('keep', 'filter_rows'), node('both', 'combine'), node('free', 'filter_rows')],
  edges: [{ source: 'img', target: 'crop' }, { source: 'crop', target: 'keep' }, { source: 'keep', target: 'both' },
    { source: 'rows', target: 'both' }, { source: 'gen', target: 'free' }],
};

test('the kinds of rows follow the edges as the backend computes them', () => {
  const kinds = streamKinds(DOC, SPECS);
  assert.deepEqual(kinds.get('keep'), ['image']);
  assert.deepEqual(kinds.get('both'), ['image', 'tabular', 'text']);
  assert.deepEqual(kinds.get('free'), []); // a generator's rows are not known
});

test('a step is refused rows of another kind, and never unknown rows', () => {
  assert.equal(connectionProblem(DOC, SPECS, 'rows', 'crop'), 'crop works on image rows, but rows gives tabular or text rows');
  assert.equal(connectionProblem(DOC, SPECS, 'both', 'crop'), null);
  assert.equal(connectionProblem(DOC, SPECS, 'gen', 'crop'), null);
  assert.equal(connectionProblem(DOC, SPECS, 'rows', 'keep'), null);
  assert.equal(fits(SPECS[3], ['tabular']), false);
  assert.equal(fits(SPECS[4], ['tabular']), true);
});
