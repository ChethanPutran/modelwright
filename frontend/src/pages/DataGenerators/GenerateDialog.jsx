// Generate… (D25 §9.5): rows and the dataset to write; a run uses the saved revision. For kinds that call a model it
// also shows the estimate (requests and the most the run can cost) and takes this run's cost cap.
import { useEffect, useState } from 'react';
import { Alert, Button, Dialog, DialogActions, DialogContent, DialogTitle, Stack, TextField, Typography } from '@mui/material';
import { errorText } from '../../utils/plannedAction';
import { estimateRun, startRun } from './api';
import { costText } from './generatorDocument';

const ESTIMATE_DELAY_MS = 400;

export default function GenerateDialog({ generator, limits, callsModel = false, onStarted, onClose }) {
  const output = generator.document.output || {};
  const ownCap = generator.document.settings?.max_cost;
  const [rows, setRows] = useState(output.default_rows || limits?.default_rows || 1000);
  const [dataset, setDataset] = useState(output.dataset_name || generator.name);
  const [cap, setCap] = useState(typeof ownCap === 'number' ? ownCap : '');
  const [estimate, setEstimate] = useState(null);
  const [state, setState] = useState({ busy: false, error: null });
  const max = limits?.max_rows || 200000;
  const validRows = Number.isInteger(rows) && rows >= 1 && rows <= max;
  const valid = validRows && dataset.trim() && (cap === '' || cap >= 0);

  useEffect(() => {
    if (!callsModel || !validRows) return undefined;
    let cancelled = false;
    const timer = setTimeout(() => {
      estimateRun(generator.id, rows)
        .then((e) => { if (!cancelled) setEstimate(e); })
        .catch(() => { if (!cancelled) setEstimate(null); });
    }, ESTIMATE_DELAY_MS);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [callsModel, generator.id, rows, validRows]);

  const start = async () => {
    setState({ busy: true, error: null });
    try {
      const body = { rows, dataset_name: dataset.trim(), ...(callsModel && cap !== '' ? { cost_cap: cap } : {}) };
      onStarted(await startRun(generator.id, body));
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
          {callsModel && (
            <TextField size="small" type="number" label="Cost cap ($)" value={cap}
              onChange={(e) => setCap(e.target.value === '' ? '' : Number(e.target.value))}
              helperText="The run stops before it would spend more and keeps its rows; 0 or empty keeps the generator's cap"
              slotProps={{ htmlInput: { min: 0, step: 0.5 } }} />
          )}
          {callsModel && estimate && (
            <Typography sx={{ fontSize: 12 }} aria-label="Estimate">
              {`About ${estimate.requests.toLocaleString()} requests, ~${estimate.input_tokens.toLocaleString()} tokens in; at most ${costText(estimate.max_cost)} if every answer is as long as allowed.`}
            </Typography>
          )}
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
