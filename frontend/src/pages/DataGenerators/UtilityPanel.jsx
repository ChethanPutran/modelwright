// Train on synthetic, test on real (D25 §8.12): pick a real dataset and its target, evaluate, and compare the three models.
import { useEffect, useState } from 'react';
import { Alert, Box, Button, MenuItem, TextField, Typography } from '@mui/material';
import { HorizontalBars } from '../../components/ui';
import Can from '../../components/ui/Can.jsx';
import { errorText } from '../../utils/plannedAction';
import { evaluateUtility, listDatasets } from './api';
import { utilityBars, utilityVerdict } from './generatorDocument';

export default function UtilityPanel({ generatorId, executionId, ownDatasetId, saved, labelColumn, onEvaluated }) {
  const [datasets, setDatasets] = useState([]);
  const [datasetId, setDatasetId] = useState(saved?.dataset_id || '');
  const [target, setTarget] = useState(saved?.target || labelColumn || '');
  const [state, setState] = useState({ busy: false, error: null });
  useEffect(() => {
    let cancelled = false;
    listDatasets().then((all) => { if (!cancelled) setDatasets((all || []).filter((d) => d.id !== ownDatasetId)); }).catch(() => {});
    return () => { cancelled = true; };
  }, [ownDatasetId]);

  const run = async () => {
    setState({ busy: true, error: null });
    try {
      onEvaluated(await evaluateUtility(generatorId, executionId, { dataset_id: datasetId, target: target.trim(), task: 'auto', test_share: 0.3 }));
      setState({ busy: false, error: null });
    } catch (e) {
      setState({ busy: false, error: errorText(e) });
    }
  };
  const bars = utilityBars(saved);
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }} aria-label="Utility">
      <Typography sx={{ fontSize: 13, fontWeight: 600 }}>Does it help? Train on generated rows, test on real ones</Typography>
      <Box sx={{ display: 'flex', gap: 1, alignItems: 'flex-start', flexWrap: 'wrap' }}>
        <TextField select size="small" label="Real dataset" value={datasetId} onChange={(e) => setDatasetId(e.target.value)} sx={{ minWidth: 220 }}
          helperText="30% of it is held out as the test set">
          {datasets.map((d) => <MenuItem key={d.id} value={d.id}>{d.version ? `${d.name} ${d.version}` : d.name}</MenuItem>)}
        </TextField>
        <TextField size="small" label="Column to predict" value={target} onChange={(e) => setTarget(e.target.value)} sx={{ minWidth: 180 }} />
        <Can action="write" what="evaluate a run">
          <Button variant="outlined" onClick={run} disabled={state.busy || !datasetId || !target.trim()} sx={{ mt: 0.25 }}>
            {state.busy ? 'Evaluating…' : saved ? 'Evaluate again' : 'Evaluate'}
          </Button>
        </Can>
      </Box>
      {state.error && <Alert severity="error">{state.error}</Alert>}
      {saved && (
        <>
          <HorizontalBars ariaLabel="Utility scores" items={bars} min={0} max={1} />
          <Typography sx={{ fontSize: 12 }}>{utilityVerdict(saved)}</Typography>
          <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>
            {`${saved.metric === 'r2' ? 'R²' : 'Macro F1'} on ${saved.test_rows.toLocaleString()} held-out rows of ${saved.dataset_name || saved.dataset_id}; predicting ${saved.target}.`}
          </Typography>
        </>
      )}
    </Box>
  );
}
