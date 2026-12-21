// Single sign-on with OIDC (ISS-0001): authorization code + PKCE, the browser as a public client (no secret).
// The access token becomes the API token (services/auth.js); the backend checks its signature, issuer and audience.
import { setToken } from './auth.js';

export const CALLBACK_PATH = '/auth/callback';
const PENDING_KEY = 'modelwright.oidc.pending';

const base64url = (bytes) => {
  let text = '';
  for (const b of bytes) text += String.fromCharCode(b);
  return btoa(text).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
};

export const randomString = (bytes = 32) => base64url(crypto.getRandomValues(new Uint8Array(bytes)));

/** RFC 7636: the S256 challenge of a code verifier. */
export async function pkceChallenge(verifier) {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(verifier));
  return base64url(new Uint8Array(digest));
}

export const redirectUri = (origin = window.location.origin) => `${origin}${CALLBACK_PATH}`;

/** The provider URL to send the browser to; `pending` is what the callback needs to finish. */
export async function authorizationRequest(config, origin, returnTo = '/') {
  const verifier = randomString(48);
  const state = randomString(16);
  const url = new URL(config.authorization_endpoint);
  url.search = new URLSearchParams({
    response_type: 'code',
    client_id: config.client_id,
    redirect_uri: redirectUri(origin),
    scope: config.scopes || 'openid',
    state,
    code_challenge: await pkceChallenge(verifier),
    code_challenge_method: 'S256',
  }).toString();
  return { url: url.toString(), pending: { state, verifier, returnTo, tokenEndpoint: config.token_endpoint, clientId: config.client_id } };
}

export async function startSignIn(config) {
  const returnTo = window.location.pathname + window.location.search;
  const { url, pending } = await authorizationRequest(config, window.location.origin, returnTo);
  window.sessionStorage.setItem(PENDING_KEY, JSON.stringify(pending));
  window.location.assign(url);
}

/** Exchange the code from the callback URL for tokens; returns where to go next. Throws a readable Error. */
export async function completeSignIn(callbackUrl, { fetchImpl = fetch, storage = window.sessionStorage, origin = window.location.origin } = {}) {
  const params = new URL(callbackUrl).searchParams;
  const pending = JSON.parse(storage.getItem(PENDING_KEY) || 'null');
  storage.removeItem(PENDING_KEY);
  if (params.get('error')) throw new Error(params.get('error_description') || params.get('error'));
  if (!pending || !params.get('state') || params.get('state') !== pending.state) {
    throw new Error('The sign-in response does not match a sign-in started here. Try again.');
  }
  const response = await fetchImpl(pending.tokenEndpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({
      grant_type: 'authorization_code',
      code: params.get('code') || '',
      redirect_uri: redirectUri(origin),
      client_id: pending.clientId,
      code_verifier: pending.verifier,
    }).toString(),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok || !body.access_token) {
    throw new Error(body.error_description || body.error || `The identity provider answered ${response.status}`);
  }
  setToken(body.access_token);
  return pending.returnTo && pending.returnTo !== CALLBACK_PATH ? pending.returnTo : '/';
}
