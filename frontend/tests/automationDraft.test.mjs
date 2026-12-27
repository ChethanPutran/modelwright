// The automation editor's draft after the list's switch is used (ISS-0463).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { withToggle } = await import('../src/pages/Automations/draft.js');

const draft = { id: 'au_1', name: 'edited', enabled: true, revision: 4 };

test('the open draft takes the new state and revision and keeps its edits', () => {
  assert.deepEqual(withToggle(draft, { id: 'au_1', name: 'stored', enabled: false, revision: 5 }), { ...draft, enabled: false, revision: 5 });
});

test('someone else\'s save in between still ends in a conflict', () => {
  assert.equal(withToggle(draft, { id: 'au_1', enabled: false, revision: 6 }).revision, 4);
});

test('switching another automation, or with no draft open, changes nothing', () => {
  assert.equal(withToggle(draft, { id: 'au_2', enabled: false, revision: 5 }), draft);
  assert.equal(withToggle(null, { id: 'au_2', enabled: false, revision: 5 }), null);
});
