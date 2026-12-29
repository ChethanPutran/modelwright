import test from 'node:test';
import assert from 'node:assert/strict';
import { inviteText, inviteToken, isInvitePage } from '../src/utils/invite.js';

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

test('the message says whether the invite was emailed, and always has the link', () => {
  const accept_url = 'https://ml.lab.example/invite#token=mwi_1';
  const sent = inviteText('Invite created', { accept_url, emailed: true });
  const failed = inviteText('Invite created', { accept_url, emailed: false, email_error: 'The sign-in was refused' });
  const off = inviteText('Invite created', { accept_url, emailed: null });
  assert.match(sent, /and emailed to them/);
  assert.match(failed, /not emailed\. The sign-in was refused\./);
  assert.doesNotMatch(off, /email/);
  for (const text of [sent, failed, off]) assert.ok(text.endsWith(accept_url));
  assert.equal(inviteText('Invite created', {}), 'Invite created.');
});
