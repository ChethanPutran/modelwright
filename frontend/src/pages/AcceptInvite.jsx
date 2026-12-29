// The page an invite link opens (/invite#token=...): the invited person gives their name and gets their account and
// first API token. It stands outside the app, which would ask for a token they do not have yet.
import { useState } from 'react';
import { Alert, Box, Button, Paper, TextField, Typography } from '@mui/material';
import { apiService } from '../services/api.jsx';
import { getToken, setToken } from '../services/auth.js';
import { inviteToken } from '../utils/invite.js';

export default function AcceptInvite() {
  const [token] = useState(() => inviteToken(window.location.hash));
  const [alreadySignedIn] = useState(() => Boolean(getToken()));
  const [name, setName] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(token ? null : 'This link has no invite in it. Copy the whole link you were sent.');
  const [joined, setJoined] = useState(null);

  const join = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const result = await apiService.request('/auth/invites/accept', { method: 'POST', data: { token, name: name.trim() } });
      setToken(result.token);
      window.history.replaceState(null, '', '/invite'); // the invite is used up
      setJoined(result);
    } catch (err) {
      setError(err?.detail || err?.message || 'The invite could not be accepted.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <Box sx={{ minHeight: '100dvh', display: 'grid', gridTemplateColumns: 'minmax(0, 1fr)', placeItems: 'center', boxSizing: 'border-box', p: 3 }}>
      {joined ? (
        <Paper sx={{ p: 4, boxSizing: 'border-box', maxWidth: 584, width: '100%' }}>
          <Typography variant="h6" component="h1" gutterBottom>Welcome, {joined.user.name}</Typography>
          <Typography
            sx={{
              color: "text.secondary",
              mb: 2
            }}>
            This browser is signed in. To sign in on another one you need this API token. It is shown only now, so save
            it somewhere safe.
          </Typography>
          <TextField
            label="Your API token" fullWidth value={joined.token} sx={{ mb: 2 }}
            slotProps={{ htmlInput: { readOnly: true, style: { fontFamily: 'monospace' }, onFocus: (e) => e.target.select() } }}
          />
          <Button variant="contained" onClick={() => window.location.assign('/')}>Open Modelwright</Button>
        </Paper>
      ) : (
        <Paper component="form" onSubmit={join} sx={{ p: 4, boxSizing: 'border-box', maxWidth: 584, width: '100%' }}>
          <Typography variant="h6" component="h1" gutterBottom>Join Modelwright</Typography>
          {error && <Alert severity="error" sx={{ mb: 2 }}>{error}</Alert>}
          {token && (
            <>
              <Typography
                sx={{
                  color: "text.secondary",
                  mb: 2
                }}>
                You have been invited. Choose the name others will see.
              </Typography>
              {alreadySignedIn && (
                <Alert severity="warning" sx={{ mb: 2 }}>
                  Someone is already signed in in this browser. Joining signs them out and the new person in.
                </Alert>
              )}
              <TextField
                label="Your name" fullWidth autoFocus autoComplete="name" value={name} sx={{ mb: 2 }}
                onChange={(e) => setName(e.target.value)} slotProps={{ htmlInput: { maxLength: 255 } }}
              />
              <Button type="submit" variant="contained" disabled={busy || !name.trim()}>Join</Button>
            </>
          )}
        </Paper>
      )}
    </Box>
  );
}
