// "Add account…": a user or service account without an email address, which signs in with API tokens only.
import { useState } from 'react';
import { Button, Dialog, DialogActions, DialogContent, DialogContentText, DialogTitle, MenuItem, Stack, TextField } from '@mui/material';

export default function AddAccountDialog({ open, roles, onClose, onAdd }) {
  const empty = { name: '', role: roles[0]?.id || '' };
  const [form, setForm] = useState(empty);
  const add = () => { onAdd({ name: form.name.trim(), role: form.role }); setForm(empty); };
  return (
    <Dialog open={open} onClose={onClose} maxWidth="xs" fullWidth>
      <DialogTitle>Add an account</DialogTitle>
      <DialogContent>
        <DialogContentText>For a script, a service or someone without email. It signs in with an API token you make for it.</DialogContentText>
        <Stack spacing={2} sx={{ mt: 2 }}>
          <TextField label="Name" autoFocus value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} />
          <TextField select label="Role" value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value })}>
            {roles.map((r) => <MenuItem key={r.id} value={r.id}>{r.id}: {r.description}</MenuItem>)}
          </TextField>
        </Stack>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Cancel</Button>
        <Button variant="contained" onClick={add} disabled={!form.name.trim()}>Add account</Button>
      </DialogActions>
    </Dialog>
  );
}
