// The text rules of the @mention autocomplete (components/collaboration/mentions.js).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { activeMention, matchMembers, insertMention, splitHandles } = await import('../src/components/collaboration/mentions.js');

const people = [
  { user_id: 'u1', name: 'Asha Kumar', email: 'asha.kumar@example.com', role: 'maintainer', handle: 'AshaKumar' },
  { user_id: 'u2', name: 'Li Wei', email: 'li.wei@example.com', role: 'developer', handle: 'LiWei' },
  { user_id: 'u3', name: 'Sam Okafor', email: null, role: 'viewer', handle: 'SamOkafor' },
];

test('the caret is inside an @query only right after the @ and its handle characters', () => {
  assert.deepEqual(activeMention('hi @li', 6), { start: 3, query: 'li' });
  assert.deepEqual(activeMention('@', 1), { start: 0, query: '' });
  assert.deepEqual(activeMention('hi @li there', 6), { start: 3, query: 'li' });
  assert.equal(activeMention('hi @li there', 12), null);
  assert.equal(activeMention('mail me at a@b.com', 18), null);
  assert.equal(activeMention('no mention', 10), null);
});

test('handles may hold letters of any script', () => {
  assert.deepEqual(activeMention('hi @Zoë', 7), { start: 3, query: 'Zoë' });
  assert.deepEqual(splitHandles('hi @ZoëONeil, see @LiWei'), ['hi ', '@ZoëONeil', ', see ', '@LiWei', '']);
});

test('members match on handle, name word or email name, handle matches first', () => {
  assert.deepEqual(matchMembers(people, 'li').map((m) => m.handle), ['LiWei']);
  assert.deepEqual(matchMembers(people, 'kum').map((m) => m.handle), ['AshaKumar']);
  assert.deepEqual(matchMembers(people, 'asha').map((m) => m.handle), ['AshaKumar']);
  assert.deepEqual(matchMembers(people, '').map((m) => m.handle), ['AshaKumar', 'LiWei', 'SamOkafor']);
  assert.deepEqual(matchMembers(people, 'zzz'), []);
  assert.equal(matchMembers(people, '', 2).length, 2);
});

test('picking replaces the @query with the handle and a space, and puts the caret after it', () => {
  assert.deepEqual(insertMention('hi @li', 6, 3, 'LiWei'), { text: 'hi @LiWei ', caret: 10 });
  assert.deepEqual(insertMention('hi @li there', 6, 3, 'LiWei'), { text: 'hi @LiWei there', caret: 10 });
  assert.deepEqual(insertMention('@', 1, 0, 'AshaKumar'), { text: '@AshaKumar ', caret: 11 });
});
