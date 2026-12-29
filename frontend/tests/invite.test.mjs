import test from 'node:test';
import assert from 'node:assert/strict';
import { inviteToken, isInvitePage } from '../src/utils/invite.js';

test('an invite link opens the invite page, with or without a slash at the end', () => {
  assert.equal(isInvitePage('/invite'), true);
  assert.equal(isInvitePage('/invite/'), true);
  assert.equal(isInvitePage('/'), false);
  assert.equal(isInvitePage('/invites'), false);
});

test('the token is read from the fragment, and a cut-off link has none', () => {
  assert.equal(inviteToken('#token=mwi_a-B_9'), 'mwi_a-B_9');
  assert.equal(inviteToken(''), '');
  assert.equal(inviteToken('#token='), '');
});
