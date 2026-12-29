// Invite links: /invite#token=... The token is in the fragment, which browsers do not send to a server, so it stays
// out of access logs.
export const INVITE_PATH = '/invite';

export const isInvitePage = (pathname) => pathname.replace(/\/+$/, '') === INVITE_PATH;

export const inviteToken = (hash) => new URLSearchParams(hash.replace(/^#/, '')).get('token') || '';

/**
 * What the Team screen says after an invite: whether it was emailed, and the one-time link to pass on by hand (an
 * email can also end up in a spam folder).
 */
export function inviteText(lead, invite) {
  const link = invite?.accept_url;
  if (!link) return `${lead}.`;
  if (invite.emailed) return `${lead} and emailed to them. If it does not arrive, send them this link (shown once): ${link}`;
  if (invite.email_error) return `${lead}, but not emailed. ${invite.email_error}. Send them this link (shown once): ${link}`;
  return `${lead}. Send them this link (shown once): ${link}`;
}
