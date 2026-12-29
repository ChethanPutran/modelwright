// An experiment (/compare?experiment=<id>): several models trained with the same data and seeds. One row per model with
// the mean of the compared metric and its 95 % interval, the difference to the baseline and whether it is significant,
// beside its size, compute and time; then every run. It refreshes while the experiment runs, can be paused, resumed or
// stopped as a whole, and can be saved as a comparison.
import { useEffect, useState } from 'react';
import { Alert, Box, Button, LinearProgress, Link, Table, TableBody, TableCell, TableHead, TableRow } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import { Panel, Pill, StatusDot, useConfirm } from '../../../components/ui';
import Can from '../../../components/ui/Can.jsx';
import PageHeading from '../../../components/ui/PageHeading';
import { LIST_PANEL_BODY_SX } from '../../../components/ui/tableStyles';
import useApiData, { errorText } from '../../../hooks/useApiData';
import { formatDuration } from '../../../utils/format';
import { controlExperiment, createComparison, getExperiment } from '../api';
import { amount, differenceText, meanText, methodText, metricName, verdict } from './experimentText';

const REFRESH_MS = 5000;
const LIVE = new Set(['pending', 'running', 'paused']);
const time = (seconds) => (seconds == null ? '—' : formatDuration(seconds) || '—');

export default function CompareExperiment({ id }) {
  const [confirm, confirmDialog] = useConfirm();
  const [notice, setNotice] = useState(null);
  const [busy, setBusy] = useState(false);
  const { data: e, loading, error, reload } = useApiData(() => getExperiment(id), `experiment|${id}`);
  const live = LIVE.has(e?.status);
  useEffect(() => {
    if (!live) return undefined;
    const timer = setInterval(reload, REFRESH_MS);
    return () => clearInterval(timer);
  }, [live, reload]);

  const act = async (work, done) => {
    setBusy(true);
    try {
      await work();
      setNotice(done ? { severity: 'success', text: done } : null);
      reload();
    } catch (err) {
      setNotice({ severity: 'error', text: errorText(err) });
    } finally {
      setBusy(false);
    }
  };
  const save = async () => {
    const name = await confirm({ title: 'Save comparison', input: { label: 'Name', value: e.name }, confirmLabel: 'Save' });
    if (name) await act(() => createComparison({ name, experiment_id: id }), `Saved as “${name}”. Find it under Compare.`);
  };
  const stop = async () => {
    const ok = await confirm({ title: `Stop “${e.name}”?`, message: 'Runs in progress are stopped and the rest are not started. Finished runs and their results are kept.', confirmLabel: 'Stop', destructive: true });
    if (ok) await act(() => controlExperiment(id, 'stop'));
  };

  if (!e) return loading ? <LinearProgress /> : <Alert severity="error">{error || 'The experiment could not be loaded'}</Alert>;
  const against = Object.fromEntries(e.comparisons.map((c) => [c.arm, c]));
  const done = e.runs.filter((r) => r.status === 'completed').length;
  const left = e.eta_seconds == null ? '' : ` · about ${time(e.eta_seconds)} left`;
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px', lineHeight: 'normal' }}>
      <PageHeading
        title={e.name}
        subtitle={`${done} of ${e.runs.length} runs completed · ${e.seeds.length} seed${e.seeds.length === 1 ? '' : 's'} on the same data${left}`}
        back={{ to: '/compare', label: 'Comparisons' }}
        beside={<Box sx={{ ml: '10px' }}><StatusDot status={e.status} /></Box>}
      >
        {live && (
          <Can action="run" what="control an experiment">
            <Button variant="outlined" disabled={busy} onClick={() => act(() => controlExperiment(id, e.status === 'paused' ? 'resume' : 'pause'))}>{e.status === 'paused' ? 'Resume' : 'Pause'}</Button>
          </Can>
        )}
        {live && <Can action="run" what="control an experiment"><Button variant="outlined" color="error" disabled={busy} onClick={stop}>Stop…</Button></Can>}
        <Can action="write" what="save a comparison"><Button variant="outlined" disabled={busy} onClick={save}>Save comparison</Button></Can>
      </PageHeading>
      {confirmDialog}
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}

      <Panel title={`Models by ${metricName(e.metric)}`} bodySx={LIST_PANEL_BODY_SX}>
        <Table size="small" aria-label="Models">
          <TableHead>
            <TableRow>
              <TableCell>Model</TableCell>
              <TableCell>{`Mean ${metricName(e.metric)} (95 % interval)`}</TableCell>
              <TableCell>{`Difference to ${e.baseline}`}</TableCell>
              <TableCell />
              <TableCell align="right">Parameters</TableCell>
              <TableCell align="right" title="Estimated operations of one run">Compute</TableCell>
              <TableCell align="right">Time per run</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {e.arms.map((arm) => {
              const found = against[arm.label];
              const says = verdict(found, e.direction);
              return (
                <TableRow key={arm.label}>
                  <TableCell sx={{ fontWeight: 600 }}>{arm.label}</TableCell>
                  <TableCell>{meanText(arm.metrics[e.metric])}</TableCell>
                  <TableCell>{arm.label === e.baseline ? 'Baseline' : differenceText(found)}</TableCell>
                  <TableCell title={found ? methodText(found) : undefined}>{says && <Pill tone={says.tone} label={says.label} />}</TableCell>
                  <TableCell align="right">{amount(arm.parameters)}</TableCell>
                  <TableCell align="right">{amount(arm.training_flops)}</TableCell>
                  <TableCell align="right">{time(arm.wall_seconds)}</TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
        <Box sx={{ p: '8px 14px 2px', fontSize: 11, color: 'text.secondary' }}>
          {`${e.direction === 'minimize' ? 'Lower' : 'Higher'} is better. `}
          {e.comparisons.map((c) => `${c.arm}: ${methodText(c)}.`).join(' ')}
        </Box>
      </Panel>

      <Panel title="Runs" bodySx={LIST_PANEL_BODY_SX}>
        <Table size="small" aria-label="Runs">
          <TableHead><TableRow><TableCell>Model</TableCell><TableCell align="right">Seed</TableCell><TableCell>Status</TableCell><TableCell align="right">{metricName(e.metric)}</TableCell><TableCell align="right">Time</TableCell><TableCell /></TableRow></TableHead>
          <TableBody>
            {e.runs.map((r) => (
              <TableRow key={`${r.arm}|${r.seed}`}>
                <TableCell>{r.arm}</TableCell>
                <TableCell align="right">{r.seed}</TableCell>
                <TableCell title={r.error || undefined}><StatusDot status={r.status} /></TableCell>
                <TableCell align="right">{r.metrics[e.metric]?.toFixed(4) ?? '—'}</TableCell>
                <TableCell align="right">{time(r.wall_seconds)}</TableCell>
                <TableCell align="right">{r.execution_id && <Link component={RouterLink} to={`/dashboard?tab=runs&run=${encodeURIComponent(r.execution_id)}`} underline="none" sx={{ fontSize: 12, color: 'primary.dark' }}>Open run</Link>}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </Panel>
    </Box>
  );
}
