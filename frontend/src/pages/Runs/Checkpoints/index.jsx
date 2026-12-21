// Checkpoints of a run (d21 "Checkpoints", /runs/:executionId/checkpoints): the tracked metric by epoch with kept,
// pruned and best marked, every checkpoint with resume, promote and download, and the retention summary.
import { useState } from 'react';
import { Alert, Box, Button, LinearProgress, Link, Table, TableBody, TableCell, TableHead, TableRow } from '@mui/material';
import { alpha } from '@mui/material/styles';
import { useNavigate, useParams } from 'react-router-dom';
import { Panel, StatusDot, cardTableSx, cardHeadSx } from '../../../components/ui';
import ActionNotice from '../../../components/ui/ActionNotice';
import PageHeading from '../../../components/ui/PageHeading';
import XYChart from '../../../components/ui/XYChart';
import useApiData from '../../../hooks/useApiData';
import usePlannedAction from '../../../hooks/usePlannedAction';
import { formatBytes } from '../../../utils/format';
import { keyLabel } from '../../../utils/metricFormat';
import { downloadArtifact, getCheckpoints, promoteCheckpoint, rerun, saveRetention } from '../api';
import PromoteDialog from './PromoteDialog';
import RetentionDialog from './RetentionDialog';
import Can from '../../../components/ui/Can.jsx';

const fmt = (v) => (typeof v === 'number' ? v.toFixed(3) : '—');
const lab = { fontSize: 11, color: 'text.secondary' };
const INCLUDES = { weights: 'weights', optimizer: 'optimizer', rng: 'RNG', scheduler: 'scheduler' };
// Sizes as the designs write them: '5 GB', '1.1 GB'.
const size = (bytes) => formatBytes(bytes).replace(/\.0 /, ' ');

/** At most six whole epoch numbers from `first` to `last`, spaced so that their labels do not overlap. */
function epochTicks(first, last) {
  const span = Math.max(1, Math.round(last) - Math.round(first));
  const step = Math.max(1, Math.ceil(span / 5));
  const ticks = [];
  for (let e = Math.round(first); e <= last; e += step) ticks.push(e);
  if (ticks[ticks.length - 1] !== Math.round(last) && last - ticks[ticks.length - 1] >= step / 2) ticks.push(Math.round(last));
  return ticks;
}

/** One legend mark of the chart: the same circle as the points it names. */
const Mark = ({ r, fill, stroke, label }) => (
  <Box component="span" sx={{ fontSize: 11, display: 'flex', alignItems: 'center', gap: '5px' }}>
    <Box component="svg" sx={{ width: 2 * r + 2, height: 2 * r + 2 }}>
      <Box component="circle" cx={r + 1} cy={r + 1} r={stroke ? r - 0.5 : r} sx={{ fill, stroke: stroke || 'none', strokeWidth: 1.5 }} />
    </Box>
    {label}
  </Box>
);

export default function Checkpoints() {
  const { executionId } = useParams();
  const navigate = useNavigate();
  const list = useApiData(() => getCheckpoints(executionId), `ck|${executionId}`);
  const action = usePlannedAction();
  const [dialog, setDialog] = useState(null);
  const c = list.data;

  if (list.error) return <Alert severity="error">{list.error}</Alert>;
  if (!c) return <LinearProgress />;

  const kept = (i) => i.state === 'kept';
  // Kept checkpoints first, then pruned ones, newest first in each.
  const items = [...c.items].sort((a, b) => (kept(b) - kept(a)) || ((b.epoch ?? b.step) - (a.epoch ?? a.step)));
  const metricKeys = [...new Set(c.items.flatMap((i) => Object.keys(i.metrics)))];
  const best = c.items.find((i) => i.id === c.best_checkpoint_id);
  const byEpoch = new Map(c.items.map((i) => [i.epoch, i]));
  const history = c.metric_history?.length
    ? c.metric_history
    : [...c.items].filter((i) => i.epoch != null).sort((a, b) => a.epoch - b.epoch).map((i) => [i.epoch, i.metrics[c.metric]]);
  const first = history.length ? history[0][0] : 1;
  const last = history.length ? history[history.length - 1][0] : 1;
  const r = c.retention;
  // The route may say 'latest' (the sidebar's Checkpoints); actions use the run the list belongs to.
  const runId = c.execution_id || executionId;
  const label = (m) => c.metric_labels?.[m] || keyLabel(m);

  const resume = async (ck) => {
    const res = await action.run(
      () => rerun(runId, { overrides: {}, deterministic: false, resume_from: { node_id: c.node_id, checkpoint_id: ck.id }, reuse_completed_steps: true }),
      'Re-run started from this checkpoint.',
    );
    if (res?.execution_id) navigate('/dashboard?tab=runs');
  };
  const download = (ck) => action.run(() => downloadArtifact(ck.uri, `checkpoint-${ck.epoch ?? ck.step}`), null);

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px', mt: '-2px', lineHeight: 'normal' }}>
      <PageHeading back={{ to: '/dashboard?tab=runs', label: `Run #${c.run_number}` }} title="Checkpoints" subtitle={c.summary}>
        <Box component="span" sx={{ ...lab, lineHeight: 'normal' }}>{`Storage used ${size(c.storage_used_bytes)}`}</Box>
        <Can action="deploy" what="change the retention policy"><Button variant="outlined" onClick={() => setDialog({ kind: 'retention' })}>Retention…</Button></Can>
      </PageHeading>
      <ActionNotice notice={action.notice} onClose={action.clear} />

      <Panel
        variant="card"
        headerSx={cardHeadSx}
        title={`${c.metric_name || label(c.metric)} by epoch`}
        actions={(
          <Box sx={{ display: 'flex', gap: '14px' }}>
            <Mark r={4} fill="primary.main" label="Kept" />
            <Mark r={4} fill="background.paper" stroke="home.faint" label="Pruned" />
            <Mark r={5} fill="success.main" label="Best" />
          </Box>
        )}
      >
        <XYChart
          look="card" width={900} pad={{ left: 48, right: 28, top: 26, bottom: 26 }} xLabelOffset={10}
          yFormat={(v) => Number(v.toPrecision(3)).toString()}
          xDomain={[first, last]}
          xTicks={epochTicks(first, last).map((e) => ({ value: e, label: `epoch ${e}`, anchor: 'middle' }))}
          series={[{
            id: 'metric', label: c.metric, dots: true,
            points: history.map(([epoch, value]) => {
              const ck = byEpoch.get(epoch);
              const isBest = ck && ck.id === c.best_checkpoint_id;
              const isKept = ck && kept(ck);
              return {
                x: epoch, y: value,
                r: isBest ? 6 : isKept ? 4.5 : 3.5,
                fill: isBest ? 'success' : isKept ? 'primary' : 'background.paper',
                stroke: isBest || isKept ? 'background.paper' : 'home.faint',
                strokeWidth: isBest || isKept ? 2 : 1.5,
                label: isBest ? `best ${value} · epoch ${epoch}` : undefined,
                tip: `Epoch ${epoch}: ${label(c.metric).toLowerCase()} ${fmt(value)} · ${isBest ? 'best, kept' : isKept ? 'kept' : 'pruned'}`,
              };
            }),
          }]}
          ariaLabel={best ? `${c.metric} by epoch; best ${fmt(best.metrics[c.metric])} at epoch ${best.epoch}` : `${c.metric} by epoch`}
        />
      </Panel>

      <Box sx={{ display: 'grid', gap: '14px', gridTemplateColumns: 'minmax(0, 1fr) 260px', alignItems: 'start' }}>
        <Panel variant="card" headerSx={cardHeadSx} title="Checkpoints" sx={{ pb: '6px' }}>
          <Table aria-label="Checkpoints" sx={cardTableSx}>
            <TableHead>
              <TableRow>
                <TableCell>Epoch</TableCell>
                <TableCell align="right">Step</TableCell>
                {metricKeys.map((m) => <TableCell key={m} align="right">{label(m)}</TableCell>)}
                <TableCell align="right">Size</TableCell>
                <TableCell>State</TableCell>
                <TableCell>Actions</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {items.map((i) => {
                const isBest = i.id === c.best_checkpoint_id;
                const isKept = kept(i);
                return (
                  <TableRow key={i.id} sx={{ bgcolor: isBest ? (t) => alpha(t.palette.success.main, 0.06) : undefined, '& td': { color: isKept ? 'text.primary' : 'text.secondary' } }}>
                    <TableCell>{`${i.epoch ?? '—'}${isBest ? ' · best' : i.is_last ? ' · last' : ''}`}</TableCell>
                    <TableCell align="right">{i.step.toLocaleString()}</TableCell>
                    {metricKeys.map((m) => (
                      <TableCell key={m} align="right" sx={{ fontWeight: isBest && m === c.metric ? 700 : 400 }}>{fmt(i.metrics[m])}</TableCell>
                    ))}
                    <TableCell align="right">{i.size_bytes != null ? formatBytes(i.size_bytes) : '—'}</TableCell>
                    <TableCell><StatusDot status={isKept ? 'completed' : 'skipped'} label={isKept ? 'Kept' : 'Pruned'} sx={{ display: 'inline', fontWeight: 400, color: 'inherit', '& > span': { display: 'inline-block', mr: '5px', verticalAlign: '1px', ...(isKept ? {} : { bgcolor: 'home.faint' }) } }} /></TableCell>
                    <TableCell>
                      {isKept && i.uri ? (
                        <Box sx={{ display: 'flex', gap: '10px', fontSize: 12, whiteSpace: 'nowrap', '& button': { fontSize: 12, color: 'primary.dark', textDecoration: 'none' } }}>
                          <Can action="write" what="resume a run"><Link component="button" type="button" onClick={() => resume(i)} disabled={action.busy}>Resume from here</Link></Can>
                          {i.promotable !== false && (
                            <Can action="write" what="promote a checkpoint"><Link component="button" type="button" onClick={() => setDialog({ kind: 'promote', checkpoint: i })}>Promote to model</Link></Can>
                          )}
                          <Link component="button" type="button" onClick={() => download(i)}>Download</Link>
                        </Box>
                      ) : <Box component="span" sx={lab}>weights deleted</Box>}
                    </TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        </Panel>
        <Panel variant="card" headerSx={cardHeadSx} title="Retention" sx={{ fontSize: 12 }}>
          <Box sx={{ display: 'grid', gridTemplateColumns: '1fr auto', gap: '6px 10px' }}>
            <Box component="span" sx={lab}>Policy</Box>
            <span>{r.policy_label || `best ${r.policy.keep_best} by ${r.policy.metric}${r.policy.keep_last ? ' + last' : ''}`}</span>
            <Box component="span" sx={lab}>Kept</Box>
            <span>{`${r.kept} · ${size(r.kept_bytes)}`}</span>
            <Box component="span" sx={lab}>Pruned</Box>
            <span>{r.pruned != null ? `${r.pruned} · ${size(r.freed_bytes)} freed` : 'not recorded'}</span>
            {r.typical_size_bytes != null && <><Box component="span" sx={lab}>Each checkpoint</Box><span>{`~ ${formatBytes(r.typical_size_bytes)}`}</span></>}
            <Box component="span" sx={lab}>Includes</Box>
            <span>{r.includes.map((k) => INCLUDES[k] || k).join(', ')}</span>
          </Box>
          {c.project_quota_bytes != null && (
            <>
              <Box sx={{ height: 8, borderRadius: '4px', bgcolor: 'divider', mt: '4px' }}>
                <Box sx={{ width: `${Math.min(100, Math.round((100 * c.project_used_bytes) / c.project_quota_bytes))}%`, height: 8, borderRadius: '4px', bgcolor: 'primary.main' }} />
              </Box>
              <Box component="span" sx={lab}>{`${size(c.project_used_bytes)} of the project’s ${size(c.project_quota_bytes)} checkpoint quota`}</Box>
            </>
          )}
          {best && c.promote_target && (
            <Box sx={{ p: '9px 11px', borderRadius: '8px', bgcolor: 'background.tint', color: 'info.main', lineHeight: 1.45 }}>
              {`Promoting epoch ${best.epoch} registers it as ${c.promote_target.model_name} v${c.promote_target.next_version} with this run as its lineage.`}
            </Box>
          )}
        </Panel>
      </Box>

      {dialog?.kind === 'retention' && (
        <RetentionDialog
          metrics={metricKeys}
          onClose={() => setDialog(null)}
          onSave={async (policy, applyToExisting) => {
            setDialog(null);
            const { quota_bytes: _quota, swept: _swept, ...body } = policy;
            const done = (saved) => (saved?.swept
              ? `Retention saved; ${saved.swept.checkpoints} checkpoint(s) deleted from existing runs, ${size(saved.swept.freed_bytes)} freed.`
              : 'Retention saved; it applies to new runs.');
            if (await action.run(() => saveRetention(body, applyToExisting), done)) list.reload();
          }}
        />
      )}
      {dialog?.kind === 'promote' && (
        <PromoteDialog
          checkpoint={dialog.checkpoint}
          defaultNote={`${dialog.checkpoint.epoch != null ? `epoch ${dialog.checkpoint.epoch}` : `step ${dialog.checkpoint.step}`}, ${c.metric} ${fmt(dialog.checkpoint.metrics[c.metric])}`}
          onClose={() => setDialog(null)}
          onPromote={async (body) => {
            const ck = dialog.checkpoint;
            setDialog(null);
            await action.run(() => promoteCheckpoint(runId, ck.id, body), (m) => `Registered as ${m.name || body.model_name} v${m.version}.`);
          }}
        />
      )}
    </Box>
  );
}
