// "Rename…" of a batch job: the name the list and the detail show instead of batch-<id> (PATCH /batch-inference/jobs/{id}).
import { useState } from 'react';
import { Alert, Button, Dialog, DialogActions, DialogContent, DialogTitle, TextField } from '@mui/material';
import { errorText } from '../../utils/plannedAction';
import { renameBatchJob } from './api';

export default function RenameJobDialog({ jobId, name, onClose, onDone }) {
  const [value, setValue] = useState(name || '');
  const [state, setState] = useState({ busy: false, error: null });
  const submit = async () => {
    setState({ busy: true, error: null });
    try {
      await renameBatchJob(jobId, value.trim());
      onDone();
    } catch (err) {
      setState({ busy: false, error: errorText(err) });
    }
  };
  return (
    <Dialog open onClose={onClose} maxWidth="xs" fullWidth aria-labelledby="rename-job-title">
      <DialogTitle id="rename-job-title" sx={{ fontSize: 15 }}>Rename batch job</DialogTitle>
      <DialogContent sx={{ pt: '8px !important' }}>
        <TextField autoFocus fullWidth size="small" label="Name" value={value} onChange={(e) => setValue(e.target.value)}
                   onKeyDown={(e) => { if (e.key === 'Enter' && value.trim()) submit(); }} slotProps={{
          htmlInput: { maxLength: 120 }
        }} />
        {state.error && <Alert severity="error" sx={{ mt: 2 }}>{state.error}</Alert>}
      </DialogContent>
      <DialogActions>
        <Button variant="outlined" onClick={onClose}>Cancel</Button>
        <Button variant="contained" onClick={submit} disabled={state.busy || !value.trim()}>Rename</Button>
      </DialogActions>
    </Dialog>
  );
}
