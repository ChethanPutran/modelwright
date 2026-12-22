// The generator's runs (D25 §9.5): status, rows, the dataset version written, with pause, resume and stop (the run
// controls of any execution). Polls while a run is active.
import { useEffect, useState } from 'react';
import { Alert, Box, Button, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import { StatusDot } from '../../components/ui';
import Can from '../../components/ui/Can.jsx';
import { errorText } from '../../utils/plannedAction';
import { formatAgo } from '../../utils/format';
import { controlRun, listRuns } from './api';
import CompareRuns from './CompareRuns.jsx';
import { costText } from './generatorDocument';

const ACTIVE = ['running', 'queued', 'pending', 'paused'];
const POLL_MS = 3000;

export default function RunsTab({ generatorId, refresh, onReport }) {
  const [state, setState] = useState({ loading: true, runs: [], error: null });
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let cancelled = false;
    let timer = null;
    listRuns(generatorId)
      .then((runs) => {
        if (cancelled) return;
        setState({ loading: false, runs: runs || [], error: null });
        if ((runs || []).some((r) => ACTIVE.includes(r.status))) timer = setTimeout(() => setTick((t) => t + 1), POLL_MS);
      })
      .catch((e) => { if (!cancelled) setState({ loading: false, runs: [], error: errorText(e) }); });
    return () => { cancelled = true; clearTimeout(timer); };
  }, [generatorId, refresh, tick]);

  const act = async (run, action) => {
    try {
      await controlRun(run.execution_id, action);
    } catch (e) {
      setState((s) => ({ ...s, error: errorText(e) }));
    }
    setTick((t) => t + 1);
  };

  if (state.loading) return <LinearProgress />;
  const hasCost = state.runs.some((r) => typeof r.cost === 'number');
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
      {state.error && <Alert severity="error">{state.error}</Alert>}
      {state.runs.length === 0 ? (
        <Typography sx={{ fontSize: 13, color: 'text.secondary' }}>No runs yet. Generate writes the rows as a new dataset version.</Typography>
      ) : (
        <Table size="small" aria-label="Runs">
          <TableHead>
            <TableRow>
              <TableCell>Status</TableCell><TableCell align="right">Rev</TableCell><TableCell align="right">Rows</TableCell>
              <TableCell>Dataset</TableCell>{hasCost && <TableCell align="right">Cost</TableCell>}<TableCell>Started</TableCell><TableCell />
            </TableRow>
          </TableHead>
          <TableBody>
            {state.runs.map((r) => (
              <TableRow key={r.execution_id}>
                <TableCell sx={{ minWidth: 150 }}>
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}><StatusDot status={r.status} size="small" />{r.status}</Box>
                  {ACTIVE.includes(r.status) && typeof r.progress === 'number' && <LinearProgress variant="determinate" value={r.progress} sx={{ mt: 0.5 }} />}
                  {r.error && <Typography sx={{ fontSize: 11, color: 'error.main' }}>{r.error}</Typography>}
                </TableCell>
                <TableCell align="right">{r.revision ? `r${r.revision}` : '—'}</TableCell>
                <TableCell align="right">{r.rows_kept != null ? `${r.rows_kept.toLocaleString()} of ${(r.rows_requested ?? r.rows_kept).toLocaleString()}` : (r.rows_requested?.toLocaleString() ?? '—')}</TableCell>
                <TableCell>{r.dataset_id ? <RouterLink to={`/datasets/${encodeURIComponent(r.dataset_id)}`}>{`${r.dataset_name} ${r.dataset_version || ''}`}</RouterLink> : '—'}</TableCell>
                {hasCost && <TableCell align="right">{costText(r.cost) || '—'}</TableCell>}
                <TableCell sx={{ whiteSpace: 'nowrap' }}>{r.started_at ? formatAgo(r.started_at) : '—'}</TableCell>
                <TableCell align="right" sx={{ whiteSpace: 'nowrap' }}>
                  <Can action="write" what="control a run">
                    {r.status === 'running' && <Button size="small" onClick={() => act(r, 'pause')}>Pause</Button>}
                    {r.status === 'paused' && <Button size="small" onClick={() => act(r, 'resume')}>Resume</Button>}
                    {ACTIVE.includes(r.status) && <Button size="small" color="error" onClick={() => act(r, 'stop')}>Stop</Button>}
                  </Can>
                  {r.dataset_id && <Button size="small" onClick={() => onReport(r.execution_id)}>Report</Button>}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      <CompareRuns generatorId={generatorId} runs={state.runs} />
    </Box>
  );
}
