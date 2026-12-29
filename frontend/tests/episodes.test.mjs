// Datasets of episodes: which inputs offer them, and the step "Use in Pipeline" opens.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { builderTarget } from '../src/pages/Datasets/builderTarget.js';
import { datasetsFor, endingText } from '../src/utils/episodes.js';

const table = { kind: 'table', path: '/t.csv' };
const episodes = { kind: 'episodes', path: '/e' };
const demos = { kind: 'demonstrations', path: '/d' };
const all = [table, episodes, demos];

test('episodes are offered only where a step reads them, and nothing else is offered there', () => {
  assert.deepEqual(datasetsFor(['episodes'], all), [episodes]);
  assert.deepEqual(datasetsFor(['demonstrations'], all), [demos]);
  assert.deepEqual(datasetsFor(['raw_data', 'clean_data'], all), [table]);
  assert.deepEqual(datasetsFor(undefined, all), [table]);
});

test('Use in Pipeline opens the step that reads the episodes, or none when its plugin is off', () => {
  const stages = [
    { id: 'training', fields: [{ key: 'dataset_path', type: 'artifact', accept: ['raw_data'] }] },
    { id: 'learn', name: 'Learn from episodes', fields: [{ key: 'episodes_path', type: 'artifact', accept: ['episodes'] }] },
  ];
  assert.deepEqual(builderTarget(episodes, stages), { stage: 'learn', config: { episodes_path: '/e' }, label: 'Learn from episodes' });
  assert.equal(builderTarget(demos, stages), null);
  assert.equal(builderTarget(table, stages).stage, 'training');
});

test('an ending that was not recorded is not called a failure', () => {
  assert.deepEqual([true, false, null].map(endingText), ['Yes', 'No', '—']);
});
