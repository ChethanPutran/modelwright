// The Runs screen's recipe line: which recipe revision configured a run, how it was asked for and what changed since.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { recipeFacts, recipeText, RERUN_SAME_RECIPE } = await import('../src/pages/Runs/RunsView/runRecipe.js');

test('a run without a recipe has no recipe line', () => {
  assert.equal(recipeFacts(null, null), null);
  assert.equal(recipeFacts({}, null), null);
  assert.equal(recipeText(null), '');
});

test('a run that took the latest revision says so and names a newer one', () => {
  const facts = recipeFacts({ id: 'rc_1', revision: 7, requested: 'latest' }, { name: 'resnet-ft', revision: 9 });
  assert.deepEqual(facts, { name: 'resnet-ft', used: 7, requested: 'latest when it started', newer: 9, missing: false });
  assert.equal(recipeText(facts), 'Recipe resnet-ft · revision 7 (latest when it started) · revision 9 is newer');
});

test('a pinned revision that is still current shows no newer one', () => {
  const facts = recipeFacts({ id: 'rc_1', revision: 4, requested: 4 }, { name: 'tabular', revision: 4 });
  assert.equal(recipeText(facts), 'Recipe tabular · revision 4 (revision 4 pinned)');
});

test('a sweep trial, which records only that its revision is pinned, says so once', () => {
  const facts = recipeFacts({ id: 'rc_1', revision: 1, requested: 'pinned' }, { name: 'tabular', revision: 1 });
  assert.equal(recipeText(facts), 'Recipe tabular · revision 1 (pinned)');
});

test('while the recipe loads, or after it was deleted, the id stands in for the name', () => {
  const loading = recipeFacts({ id: 'rc_2', revision: 1, requested: 'latest' }, null);
  assert.equal(recipeText(loading), 'Recipe rc_2 · revision 1 (latest when it started)');
  const gone = recipeFacts({ id: 'rc_2', revision: 1, requested: 'latest' }, null, true);
  assert.equal(recipeText(gone), 'Recipe rc_2 · revision 1 (latest when it started) · the recipe was deleted');
});

test('running again repeats every step', () => {
  assert.deepEqual(RERUN_SAME_RECIPE, { reuse_completed_steps: false });
});
