// A random sample of a run's rows to look at (D25 §6, §8.12): mark the bad ones and exclude them from later runs.
import { useCallback, useEffect, useState } from 'react';
import { Alert, Box, Button, Checkbox, LinearProgress, Typography } from '@mui/material';
import Can from '../../components/ui/Can.jsx';
import { errorText } from '../../utils/plannedAction';
import { getSample, updateExclusions } from './api';
import { rowSummary } from './generatorDocument';

const SAMPLE_ROWS = 24;

export default function SpotCheckGrid({ generatorId, executionId, revision, onExcluded }) {
  const [seed, setSeed] = useState(0);
  const [state, setState] = useState({ loading: true, sample: null, error: null });
  const [marked, setMarked] = useState(new Set());
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => {
    let cancelled = false;
    setState((s) => ({ ...s, loading: true }));
    getSample(generatorId, executionId, SAMPLE_ROWS, seed)
      .then((sample) => { if (!cancelled) { setState({ loading: false, sample, error: null }); setMarked(new Set()); } })
      .catch((e) => { if (!cancelled) setState({ loading: false, sample: null, error: errorText(e) }); });
    return () => { cancelled = true; };
  }, [generatorId, executionId, seed]);
  useEffect(() => load(), [load]);

  const toggle = (key) => setMarked((m) => { const next = new Set(m); if (next.has(key)) next.delete(key); else next.add(key); return next; });
  const exclude = async () => {
    setBusy(true);
    try {
      onExcluded(await updateExclusions(generatorId, [...marked], revision));
      load();
    } catch (e) {
      setState((s) => ({ ...s, error: e?.httpStatus === 409 ? 'The generator was saved elsewhere since you opened it. Reload and try again.' : errorText(e) }));
    } finally {
      setBusy(false);
    }
  };

  if (state.loading && !state.sample) return <LinearProgress />;
  const rows = state.sample?.rows || [];
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }} aria-label="Spot check">
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap' }}>
        <Typography sx={{ fontSize: 13, fontWeight: 600, flex: 1 }}>Spot check</Typography>
        <Button size="small" onClick={() => setSeed((s) => s + 1)}>Another sample</Button>
        <Can action="write" what="exclude rows from a generator">
          <Button size="small" variant="contained" disabled={busy || marked.size === 0} onClick={exclude}>
            {`Exclude ${marked.size || ''} marked row${marked.size === 1 ? '' : 's'}`.replace('  ', ' ')}
          </Button>
        </Can>
      </Box>
      {state.error && <Alert severity="error">{state.error}</Alert>}
      <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>
        Mark rows that look wrong. Excluded rows are left out of this generator's later runs; the dataset already written is not changed.
      </Typography>
      <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))', gap: 1 }}>
        {rows.map((row) => (
          <Box key={row.key} sx={{ border: 1, borderColor: marked.has(row.key) ? 'error.main' : 'divider', borderRadius: 1, p: 1, display: 'flex', gap: 0.5, opacity: row.excluded ? 0.5 : 1 }}>
            <Checkbox size="small" checked={row.excluded || marked.has(row.key)} disabled={row.excluded} onChange={() => toggle(row.key)} sx={{ p: 0.5, alignSelf: 'flex-start' }} slotProps={{
              input: { 'aria-label': `Mark row ${row.key} as bad` }
            }} />
            <Typography sx={{ fontSize: 12, wordBreak: 'break-word' }}>{rowSummary(row.fields)}{row.excluded ? ' (excluded)' : ''}</Typography>
          </Box>
        ))}
      </Box>
    </Box>
  );
}
