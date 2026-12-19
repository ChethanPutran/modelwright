// The assistant chat's message handling (Model Studio panel and Pipeline Canvas): pending messages, failed replies,
// proposal decisions and follow-up chips.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const m = await import('../src/pages/ModelStudio/assistantMessages.js');

const reply = (id, proposals = [], suggestions = []) => ({ id, role: 'assistant', text: 'ok', proposals, based_on: [], suggestions });

test('a pending message is shown, then followed by the reply', () => {
  const first = m.pendingUserMessage('Why is it red?');
  const second = m.pendingUserMessage('And now?');
  assert.notEqual(first.id, second.id);
  assert.equal(first.pending, true);
  const shown = m.withReply([first], first.id, reply('am_2'));
  assert.deepEqual(shown.map((x) => [x.id, x.role, x.pending]), [[first.id, 'user', false], ['am_2', 'assistant', undefined]]);
});

test('a failed reply removes only its pending message', () => {
  const kept = reply('am_1');
  const pending = m.pendingUserMessage('hi');
  assert.deepEqual(m.withoutMessage([kept, pending], pending.id), [kept]);
});

test('a decision replaces the proposal wherever it is shown, and leaves other messages as they were', () => {
  const p1 = { id: 'ap_1', status: 'pending', applied_step_ids: [] };
  const p2 = { id: 'ap_2', status: 'pending', applied_step_ids: [] };
  const other = reply('am_1', [p2]);
  const messages = [other, reply('am_3', [p1])];
  const next = m.withProposal(messages, { ...p1, status: 'partially_applied', applied_step_ids: ['s1'] });
  assert.equal(next[0], other);
  assert.deepEqual(next[1].proposals, [{ id: 'ap_1', status: 'partially_applied', applied_step_ids: ['s1'] }]);
});

test('the chips are those of the latest reply', () => {
  assert.deepEqual(m.latestSuggestions([]), []);
  const messages = [reply('am_1', [], ['Old']), m.pendingUserMessage('x'), reply('am_3', [], ['Show the log'])];
  assert.deepEqual(m.latestSuggestions(messages), ['Show the log']);
  assert.deepEqual(m.latestSuggestions([...messages, m.pendingUserMessage('y')]), ['Show the log']);
});
