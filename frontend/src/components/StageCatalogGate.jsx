import { useEffect, useState } from 'react';
import { Box, Button, CircularProgress, Divider, Paper, TextField, Typography } from '@mui/material';
import { loadStageDefinitions } from '../constants/pipelineStages';
import { apiService } from '../services/api.jsx';
import { AUTH_REQUIRED_EVENT, getToken, setToken } from '../services/auth.js';
import { CALLBACK_PATH, completeSignIn, startSignIn } from '../services/oidc.js';

// Back from the identity provider: exchange the code before anything calls the API.
const finishSignIn = () => (window.location.pathname === CALLBACK_PATH
  ? completeSignIn(window.location.href).then((next) => window.history.replaceState(null, '', next))
  : Promise.resolve());

/**
 * Renders its children only once the stage catalog has been loaded from the
 * backend.  If the backend cannot be reached it shows a retry screen rather
 * than an empty page; if it asks for an API token (401) it asks for one, or
 * offers single sign-on when the backend has an OIDC provider.
 */
export default function StageCatalogGate({ children }) {
  const [state, setState] = useState({ status: 'loading', error: null });
  const [attempt, setAttempt] = useState(0);
  const [draft, setDraft] = useState('');
  const [sso, setSso] = useState(null);

  useEffect(() => {
    let cancelled = false;
    finishSignIn()
      .catch((err) => {
        window.history.replaceState(null, '', '/');
        throw Object.assign(err, { httpStatus: 401 });
      })
      .then(() => loadStageDefinitions({ force: attempt > 0 }))
      .then(() => !cancelled && setState({ status: 'ready', error: null }))
      .catch((err) => !cancelled && setState(
        err?.httpStatus === 401
          ? { status: 'auth', error: err instanceof Error ? err.message : getToken() ? 'The saved token was not accepted.' : null }
          : { status: 'error', error: err?.detail || err?.message || String(err) },
      ));
    return () => { cancelled = true; };
  }, [attempt]);

  // A token can stop working while the app is open (revoked or changed on the server).
  useEffect(() => {
    const onAuthRequired = () => setState({ status: 'auth', error: 'The API asked for a valid token.' });
    window.addEventListener(AUTH_REQUIRED_EVENT, onAuthRequired);
    return () => window.removeEventListener(AUTH_REQUIRED_EVENT, onAuthRequired);
  }, []);

  // Offer single sign-on when the backend has an identity provider (GET /auth/config is open).
  useEffect(() => {
    if (state.status !== 'auth') return undefined;
    let cancelled = false;
    apiService.getAuthConfig()
      .then((config) => !cancelled && setSso(config?.oidc?.enabled ? config.oidc : null))
      .catch(() => !cancelled && setSso(null));
    return () => { cancelled = true; };
  }, [state.status]);

  if (state.status === 'ready') return children;

  const retry = () => {
    setState({ status: 'loading', error: null });
    setAttempt((n) => n + 1);
  };

  const submitToken = (e) => {
    e.preventDefault();
    setToken(draft.trim());
    setDraft('');
    retry();
  };

  return (
    <Box sx={{ minHeight: '100dvh', display: 'grid', gridTemplateColumns: 'minmax(0, 1fr)', placeItems: 'center', boxSizing: 'border-box', p: 3 }}>
      {state.status === 'loading' ? (
        <Box sx={{ textAlign: 'center' }}>
          <CircularProgress />
          <Typography
            sx={{
              color: "text.secondary",
              mt: 2
            }}>
            Loading pipeline stages from the backend…
          </Typography>
        </Box>
      ) : state.status === 'auth' ? (
        <Paper component="form" onSubmit={submitToken} sx={{ p: 4, boxSizing: 'border-box', maxWidth: 584, width: '100%' }}>
          <Typography variant="h6" gutterBottom>Sign in</Typography>
          {state.error && (
            <Typography variant="body2" color="error" sx={{ mb: 2 }}>{state.error}</Typography>
          )}
          {sso && (
            <>
              <Button variant="contained" fullWidth sx={{ mb: 2 }} onClick={() => startSignIn(sso)}>
                Sign in with single sign-on
              </Button>
              <Divider sx={{ mb: 2 }}>or use an API token</Divider>
            </>
          )}
          <Typography
            sx={{
              color: "text.secondary",
              mb: 2
            }}>
            This backend only answers requests that carry an API token. Create one on the Team and access page, or ask
            an administrator. It is stored in this browser only.
          </Typography>
          <TextField
            label="API token"
            type="password"
            autoComplete="off"
            fullWidth
            autoFocus
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            sx={{ mb: 2 }}
          />
          <Button type="submit" variant={sso ? 'outlined' : 'contained'} disabled={!draft.trim()}>Use token</Button>
        </Paper>
      ) : (
        <Paper sx={{ p: 4, boxSizing: 'border-box', maxWidth: 584, minWidth: 0 }}>
          <Typography variant="h6" gutterBottom>Backend unreachable</Typography>
          <Typography
            sx={{
              color: "text.secondary",
              mb: 1
            }}>
            The pipeline stage catalog could not be loaded. Check that the
            backend is running, then retry.
          </Typography>
          <Typography variant="body2" sx={{ mb: 3, fontFamily: 'monospace', overflowWrap: 'anywhere' }}>
            {typeof state.error === 'string' ? state.error : JSON.stringify(state.error)}
          </Typography>
          <Button variant="contained" onClick={retry}>Retry</Button>
        </Paper>
      )}
    </Box>
  );
}
