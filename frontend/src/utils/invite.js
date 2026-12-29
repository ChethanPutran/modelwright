// Invite links: /invite#token=... The token is in the fragment, which browsers do not send to a server, so it stays
// out of access logs.
export const INVITE_PATH = '/invite';

export const isInvitePage = (pathname) => pathname.replace(/\/+$/, '') === INVITE_PATH;

export const inviteToken = (hash) => new URLSearchParams(hash.replace(/^#/, '')).get('token') || '';
