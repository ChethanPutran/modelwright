// Edit your own profile (display name and email): PATCH /auth/me. The sign-in identity and the role are not editable
// here (an admin changes the role on the Team and access page).
import { useState } from 'react';
import { Alert, Button, Dialog, DialogActions, DialogContent, DialogTitle, Stack, TextField, Typography } from '@mui/material';
import { apiService } from '../services/api.jsx';
import { errorText } from '../utils/plannedAction';

export default function ProfileDialog({ me, onClose, onSaved }) {
  const [name, setName] = useState(me.name || '');
  const [email, setEmail] = useState(me.email || '');
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const changed = name.trim() !== (me.name || '') || email.trim() !== (me.email || '');

  const save = async () => {
    setBusy(true);
    setError(null);
    try {
      const updated = await apiService.updateMyProfile({ name: name.trim(), email: email.trim() });
      onSaved(updated);
    } catch (err) {
      setError(errorText(err));
      setBusy(false);
    }
  };

  return (
    <Dialog open onClose={busy ? undefined : onClose} maxWidth="xs" fullWidth>
      <DialogTitle>Edit profile</DialogTitle>
      <DialogContent>
        <Stack spacing={2} sx={{ pt: 1 }}>
          {error && <Alert severity="error">{error}</Alert>}
          <TextField label="Name" value={name} autoFocus onChange={(e) => setName(e.target.value)}
            error={!name.trim()} helperText={name.trim() ? ' ' : 'A name is required'} slotProps={{
            htmlInput: { maxLength: 255 }
          }} />
          <TextField label="Email" type="email" value={email} onChange={(e) => setEmail(e.target.value)}
            helperText="Optional. Teammates see it on the team list." slotProps={{
            htmlInput: { maxLength: 255 }
          }} />
          <Typography variant="caption" sx={{
            color: "text.secondary"
          }}>
            Role: {me.role}. Only an admin can change it.
          </Typography>
        </Stack>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose} disabled={busy}>Cancel</Button>
        <Button variant="contained" onClick={save} disabled={busy || !changed || !name.trim()}>Save</Button>
      </DialogActions>
    </Dialog>
  );
}
