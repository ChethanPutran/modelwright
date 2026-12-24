// API token for a backend that has API_TOKENS set (ISS-0001). Kept in this browser only.
import { clearApiDataCache } from './apiDataCache.js';

const KEY = 'modelwright.auth.token';
export const AUTH_REQUIRED_EVENT = 'modelwright:auth-required';

export const getToken = () => {
  try {
    return window.localStorage.getItem(KEY) || '';
  } catch {
    return '';
  }
};

export const setToken = (token) => {
  clearApiDataCache(); // what was loaded belongs to the previous token
  try {
    if (token) window.localStorage.setItem(KEY, token);
    else window.localStorage.removeItem(KEY);
  } catch {
    /* storage disabled: the token lasts until the page closes */
  }
};

export const signalAuthRequired = () => window.dispatchEvent(new Event(AUTH_REQUIRED_EVENT));

/**
 * Forget this browser's token and leave: single sign-on users also end their session at the provider (`config` is
 * GET /auth/config, `me` GET /auth/me); everyone else lands on the start page, which asks for a token again.
 */
export function signOutUser(me, config) {
  setToken('');
  const endSession = config?.oidc?.end_session_endpoint;
  if (me?.via === 'oidc' && endSession) {
    const url = new URL(endSession);
    url.searchParams.set('client_id', config.oidc.client_id);
    url.searchParams.set('post_logout_redirect_uri', window.location.origin);
    window.location.assign(url.toString());
  } else {
    window.location.assign('/');
  }
}
