// PKCE sign-in helpers (ISS-0001): RFC 7636 challenge, the authorization URL, and the callback checks.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { authorizationRequest, completeSignIn, pkceChallenge } from '../src/services/oidc.js';

const config = {
  authorization_endpoint: 'https://idp.test/auth',
  token_endpoint: 'https://idp.test/token',
  client_id: 'ui',
  scopes: 'openid email',
};

const memoryStorage = () => {
  const data = new Map();
  return { getItem: (k) => data.get(k) ?? null, setItem: (k, v) => data.set(k, v), removeItem: (k) => data.delete(k) };
};

test('the S256 challenge matches RFC 7636 appendix B', async () => {
  assert.equal(await pkceChallenge('dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk'), 'E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM');
});

test('the authorization request carries the challenge and state, and the callback exchanges the code', async () => {
  const { url, pending } = await authorizationRequest(config, 'http://ui.test', '/studio/models');
  const params = new URL(url).searchParams;
  assert.equal(params.get('client_id'), 'ui');
  assert.equal(params.get('redirect_uri'), 'http://ui.test/auth/callback');
  assert.equal(params.get('code_challenge_method'), 'S256');
  assert.equal(params.get('code_challenge'), await pkceChallenge(pending.verifier));

  const storage = memoryStorage();
  storage.setItem('modelwright.oidc.pending', JSON.stringify(pending));
  let sent = null;
  const fetchImpl = async (endpoint, init) => {
    sent = { endpoint, body: new URLSearchParams(init.body) };
    return { ok: true, status: 200, json: async () => ({ access_token: 'at' }) };
  };
  const next = await completeSignIn(`http://ui.test/auth/callback?code=c1&state=${pending.state}`, { fetchImpl, storage, origin: 'http://ui.test' });
  assert.equal(next, '/studio/models');
  assert.equal(sent.endpoint, 'https://idp.test/token');
  assert.equal(sent.body.get('code_verifier'), pending.verifier);
  assert.equal(sent.body.get('code'), 'c1');
  assert.equal(storage.getItem('modelwright.oidc.pending'), null, 'one use only');
});

test('a callback with a foreign state or an error is refused', async () => {
  const { pending } = await authorizationRequest(config, 'http://ui.test');
  const storage = memoryStorage();
  storage.setItem('modelwright.oidc.pending', JSON.stringify(pending));
  const fetchImpl = async () => assert.fail('no token request for a forged callback');
  await assert.rejects(completeSignIn('http://ui.test/auth/callback?code=c&state=forged', { fetchImpl, storage, origin: 'http://ui.test' }), /does not match/);
  await assert.rejects(
    completeSignIn('http://ui.test/auth/callback?error=access_denied&error_description=Denied', { fetchImpl, storage, origin: 'http://ui.test' }),
    /Denied/,
  );
});
