// The confirmation every destructive or admin action asks before it runs (delete, remove, revoke, upgrade), and the
// one-field prompt of a create or rename: a title, what will happen, Cancel and the action.
// Ask through `useConfirm()`: render its `dialog` once, then
//   `await confirm({ title, message, confirmLabel, destructive })` resolves true when the user confirms, false if not;
//   `await confirm({ title, input: { label, value } })` resolves the trimmed text entered, or null when cancelled.
import { useState } from 'react';
import { Button, Dialog, DialogActions, DialogContent, DialogTitle, TextField, Typography } from '@mui/material';

export default function ConfirmDialog({
  open, title, message, confirmLabel = 'Confirm', destructive = false, input = null, onConfirm, onCancel,
}) {
  const [text, setText] = useState(input?.value || '');
  const blank = input && !text.trim();
  const submit = () => { if (!blank) onConfirm(input ? text.trim() : true); };
  return (
    <Dialog open={open} onClose={onCancel} maxWidth="xs" fullWidth aria-labelledby="confirm-dialog-title">
      <DialogTitle id="confirm-dialog-title" sx={{ fontSize: 15 }}>{title}</DialogTitle>
      {(message || input) && (
        <DialogContent>
          {message && <Typography sx={{ fontSize: 13, lineHeight: 1.5, color: 'text.secondary', whiteSpace: 'pre-line' }}>{message}</Typography>}
          {input && (
            <TextField
              autoFocus fullWidth size="small" label={input.label} value={text} sx={{ mt: message ? 2 : 1 }}
              onChange={(e) => setText(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') submit(); }}
            />
          )}
        </DialogContent>
      )}
      <DialogActions>
        <Button variant="outlined" onClick={onCancel}>Cancel</Button>
        <Button variant="contained" color={destructive ? 'error' : 'primary'} onClick={submit} disabled={Boolean(blank)} autoFocus={!input}>
          {confirmLabel}
        </Button>
      </DialogActions>
    </Dialog>
  );
}
