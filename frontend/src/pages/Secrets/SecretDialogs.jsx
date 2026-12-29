// "Edit" (scope, stages, delete) and "Rotate…" (a new value) dialogs for one secret.
import { useState } from 'react';
import { Button, Dialog, DialogActions, DialogContent, DialogTitle, Stack, TextField, Typography } from '@mui/material';
import RotationField from './RotationField';
import { rotationDays, rotationValid } from './rotation';
import SecretAccessFields from './SecretAccessFields';
import Can from '../../components/ui/Can.jsx';

export function EditSecretDialog({ secret, stages, runs, onClose, onSave, onDelete, onRotate }) {
  const [form, setForm] = useState({ scope: secret.scope, execution_id: secret.execution_id, stages: secret.stages });
  // The policy field shows the secret's own policy; empty means the project default (sent as null).
  const [rotation, setRotation] = useState(secret.own_rotation_policy ? String(secret.rotation_policy_days) : '');
  return (
    <Dialog open onClose={onClose} maxWidth="xs" fullWidth>
      <DialogTitle sx={{ fontFamily: 'monospace' }}>{secret.name}</DialogTitle>
      <DialogContent>
        <Stack spacing={2} sx={{ mt: 1 }}>
          <SecretAccessFields value={form} onChange={setForm} stages={stages} runs={runs} />
          <RotationField value={rotation} onChange={setRotation} />
          <Typography variant="caption" sx={{
            color: "text.secondary"
          }}>To change the value, rotate the secret.</Typography>
        </Stack>
      </DialogContent>
      <DialogActions>
        <Can action="deploy" what="delete a secret"><Button color="error" onClick={() => onDelete(secret)}>Delete</Button></Can>
        {onRotate && <Can action="deploy" what="rotate a secret"><Button onClick={() => onRotate(secret)} sx={{ mr: 'auto' }}>Rotate…</Button></Can>}
        {!onRotate && <span style={{ marginRight: 'auto' }} />}
        <Button onClick={onClose}>Cancel</Button>
        <Can action="deploy" what="change a secret"><Button variant="contained" disabled={!form.stages.length || !rotationValid(rotation)} onClick={() => onSave(secret, { ...form, rotation_policy_days: rotationDays(rotation) })}>Save</Button></Can>
      </DialogActions>
    </Dialog>
  );
}

export function RotateSecretDialog({ secret, onClose, onRotate }) {
  const [value, setValue] = useState('');
  return (
    <Dialog open onClose={onClose} maxWidth="xs" fullWidth>
      <DialogTitle>Rotate {secret.name}</DialogTitle>
      <DialogContent>
        <TextField
          fullWidth autoFocus size="small" type="password" label="New value" autoComplete="off" sx={{ mt: 1 }}
          value={value} onChange={(e) => setValue(e.target.value)}
          helperText="Runs that start after this use the new value."
        />
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Cancel</Button>
        <Can action="deploy" what="rotate a secret"><Button variant="contained" disabled={!value} onClick={() => onRotate(secret, value)}>Rotate</Button></Can>
      </DialogActions>
    </Dialog>
  );
}
