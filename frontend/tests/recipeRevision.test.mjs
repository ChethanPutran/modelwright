// A recipe's past revision in the editor (GET /recipes/{id}?revision=): read only, a picker and restore.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { isPastRevision, revisionChoices, restoreBody } = await import('../src/pages/Recipes/recipeRevision.js');
const { recipeLink } = await import('../src/pages/Runs/RunsView/runRecipe.js');

const revisions = [
  { revision: 3, saved_at: '2026-12-21T10:00:00Z', viewable: true },
  { revision: 2, saved_at: '2026-12-20T10:00:00Z', viewable: true },
  { revision: 1, saved_at: '2026-12-19T10:00:00Z', viewable: false },
];

test('only an older revision than the newest is read only', () => {
  assert.equal(isPastRevision(null), false);
  assert.equal(isPastRevision({ revision: 3, current_revision: 3 }), false);
  assert.equal(isPastRevision({ revision: 2, current_revision: 3 }), true);
  assert.equal(isPastRevision({ revision: 4 }), false); // an older API without current_revision
});

test('the picker lists the revisions that can be opened, the newest marked', () => {
  assert.deepEqual(revisionChoices({ revision: 2, current_revision: 3, revisions }), [
    { id: '3', label: 'Revision 3 (latest)' },
    { id: '2', label: 'Revision 2' },
  ]);
  assert.deepEqual(revisionChoices(null), []);
});

test('restoring sends the past revision as a new save', () => {
  const past = { revision: 2, name: 'gpt', dataset_id: 'ds_1', model_name: null, settings: { lr: 1 }, stages: { evaluation: { criteria: 'accuracy >= 0.9' } } };
  assert.deepEqual(restoreBody(past, ['name', 'dataset_id', 'model_name']), {
    name: 'gpt', dataset_id: 'ds_1', model_name: null, settings: { lr: 1 }, yaml: null, stages: { evaluation: { criteria: 'accuracy >= 0.9' } },
  });
});

test('a run links to the recipe revision it used', () => {
  assert.equal(recipeLink({ id: 'rc_1', revision: 7, requested: 'latest' }), '/recipes/rc_1?revision=7');
});
