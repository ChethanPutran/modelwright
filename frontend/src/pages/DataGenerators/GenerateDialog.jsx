// Generate… (D25 §9.5): rows and the dataset to write; a run uses the saved revision.
import { useState } from 'react';
import { Alert, Button, Dialog, DialogActions, DialogContent, DialogTitle, Stack, TextField, Typography } from '@mui/material';
import { errorText } from '../../utils/plannedAction';
import { startRun } from './api';

export default function GenerateDialog({ generator, limits, onStarted, onClose }) {
  const output = generator.document.output || {};
  const [rows, setRows] = useState(output.default_rows || limits?.default_rows || 1000);
  const [dataset, setDataset] = useState(output.dataset_name || generator.name);
  const [state, setState] = useState({ busy: false, error: null });
  const max = limits?.max_rows || 200000;
  const valid = Number.isInteger(rows) && rows >= 1 && rows <= max && dataset.trim();
  const start = async () => {
    setState({ busy: true, error: null });
    try {
      onStarted(await startRun(generator.id, { rows, dataset_name: dataset.trim() }));
    } catch (e) {
      setState({ busy: false, error: errorText(e) });
    }
  };
  return (
    <Dialog open onClose={onClose} fullWidth maxWidth="xs" aria-labelledby="generate-title">
      <DialogTitle id="generate-title">{`Generate with ${generator.name}`}</DialogTitle>
      <DialogContent>
        <Stack spacing={2} sx={{ pt: 1 }}>
          <TextField size="small" type="number" label="Rows" value={rows} onChange={(e) => setRows(e.target.value === '' ? '' : Number(e.target.value))}
            helperText={`1 to ${max.toLocaleString()}; the verifiers may keep fewer`} slotProps={{ htmlInput: { min: 1, max } }} />
          <TextField size="small" label="Dataset" value={dataset} onChange={(e) => setDataset(e.target.value)}
            helperText="Generating again into the same name adds a version" slotProps={{ htmlInput: { maxLength: 120 } }} />
          <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{`Uses revision r${generator.revision}, seed ${generator.document.seed}.`}</Typography>
          {state.error && <Alert severity="error">{state.error}</Alert>}
        </Stack>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Cancel</Button>
        <Button variant="contained" onClick={start} disabled={state.busy || !valid}>Generate</Button>
      </DialogActions>
    </Dialog>
  );
}
