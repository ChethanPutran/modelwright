// Why a run failed (d21 "FailedRun", /runs/:executionId/failure?step=<node>): the steps, the error with its likely
// cause and a log excerpt, the step's GPU memory over time, suggested fixes and the machine at failure.
import { Alert, Box, Button, LinearProgress } from '@mui/material';
import { Link as RouterLink, useNavigate, useParams, useSearchParams } from 'react-router-dom';
import { DesignIcon, Panel, flowingBleedSx, cardHeadSx } from '../../../components/ui';
import { MONO_STACK } from '../../../components/Theme';
import ActionNotice from '../../../components/ui/ActionNotice';
import PageHeading from '../../../components/ui/PageHeading';
import StepStrip from '../../../components/ui/StepStrip';
import XYChart from '../../../components/ui/XYChart';
import useApiData from '../../../hooks/useApiData';
import usePlannedAction from '../../../hooks/usePlannedAction';
import { formatDuration, formatStamp } from '../../../utils/format';
import { getFailure, getResources, rerun } from '../api';
import { secondsBetween } from '../time';
import Can from '../../../components/ui/Can.jsx';

// The button of each fix action (the contract's SuggestedFix.action values).
const FIX_BUTTON = { rerun: 'Retry', edit_recipe: 'Edit Recipe', open_checkpoints: 'Open Checkpoints' };
const LINE = { error: 'terminal.error', warning: 'terminal.warning' };
const lab = { fontSize: 12, color: 'text.secondary' };
const dot = (color) => ({ display: 'inline-block', width: 7, height: 7, borderRadius: '50%', mr: '5px', verticalAlign: '1px', bgcolor: color });
const grid = { display: 'grid', gap: '14px', gridTemplateColumns: { xs: 'minmax(0, 1fr)', sm: 'minmax(0, 1.25fr) minmax(0, 1fr)' } };

/** Where the step failed, as its strip line: "failed · epoch 3, step 412". */
const failedNote = (at) => ['failed', [at.epoch != null && `epoch ${at.epoch}`, at.step != null && `step ${at.step}`].filter(Boolean).join(', ')]
  .filter(Boolean).join(' · ');

/** The y axis of the memory chart: grid lines a third of the limit apart (rounded), half a step of room above it. */
function memoryAxis(limit, values) {
  const top = limit || Math.max(...values, 1);
  const step = [1, 2, 4, 8, 16, 32, 64, 128].find((s) => s >= top / 3) || 128;
  return { domain: [0, top + step / 2], ticks: Array.from({ length: Math.ceil(top / step) }, (_, i) => i * step) };
}

export default function FailedRun() {
  const { executionId } = useParams();
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const step = params.get('step');
  const failure = useApiData(() => getFailure(executionId, step), `fail|${executionId}|${step}`);
  const f = failure.data;
  const nodeId = f?.node_id;
  const usage = useApiData(() => nodeId && getResources(executionId, nodeId), `res|${executionId}|${nodeId}`);
  const action = usePlannedAction();
  const u = usage.data;
  const run = f?.run;

  const applyFix = async (fix) => {
    if (fix.action === 'open_checkpoints') { navigate(`/runs/${encodeURIComponent(executionId)}/checkpoints`); return; }
    if (fix.action === 'edit_recipe') { navigate('/recipes'); return; }
    const res = await action.run(() => rerun(executionId, fix.rerun), 'Re-run started.');
    if (res?.execution_id) navigate('/dashboard?tab=runs');
  };
  const primary = f?.suggested_fixes.find((x) => x.primary);
  const limit = u?.limits.gpu_memory_gb;
  const points = (u?.samples || []).filter((p) => p.gpu_memory_gb != null).map((p, i) => ({ x: p.step ?? i, y: p.gpu_memory_gb, tip: `${p.step != null ? `step ${p.step}` : p.t}: ${p.gpu_memory_gb} GB` }));
  const axis = memoryAxis(limit, points.map((p) => p.y));
  if (points.length && limit != null && points[points.length - 1].y >= limit) {
    // The point where it ran out of memory.
    Object.assign(points[points.length - 1], { r: 5, fill: 'error', stroke: 'background.paper', strokeWidth: 2 });
  }

  return (
    <Box sx={{ ...flowingBleedSx, flexDirection: 'column' }}>
      <PageHeading
        title={run ? `Run #${run.number} · ${run.pipeline_name}` : 'Failed run'}
        subtitle={run ? [
          run.started_at && `Started ${formatStamp(run.started_at)}`,
          run.ended_at && `stopped after ${formatDuration(secondsBetween(run.started_at, run.ended_at), { spaced: true })}`,
          run.machine,
        ].filter(Boolean).join(' · ') : null}
        beside={f && <Box component="span" sx={{ fontSize: 12, fontWeight: 600, color: 'error.main', lineHeight: 'normal' }}><Box component="span" sx={dot('error.main')} />Failed</Box>}
      >
        <Button variant="outlined" component={RouterLink} to={`/dashboard?tab=logs&run=${encodeURIComponent(executionId)}`}>Open Full Logs</Button>
        <Button variant="outlined" disabled={!f} onClick={() => navigator.clipboard?.writeText(`${f.error_type}: ${f.message}`)}>Copy Error</Button>
        {primary && <Can action="write" what="apply a fix"><Button variant="contained" disabled={action.busy} onClick={() => applyFix(primary)}>{primary.button_label || primary.title}</Button></Can>}
      </PageHeading>
      <ActionNotice notice={action.notice} onClose={action.clear} />
      {failure.loading && <LinearProgress />}
      <Box sx={{ p: '16px 20px', display: 'flex', flexDirection: 'column', gap: '14px', overflowY: 'auto' }}>
        {failure.error && <Alert severity="error">{failure.error}</Alert>}
        {run && (
          <StepStrip look="design" steps={run.steps.map((s) => ({
            key: s.node_id, name: s.name, status: s.status,
            sub: s.node_id === f.node_id ? failedNote(f.failed_at) : s.note || s.status,
          }))} />
        )}
        {f && (
          <>
            <Box sx={grid}>
              <Panel variant="card" headerSx={cardHeadSx} sx={{ borderColor: 'line.error' }}>
                <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <DesignIcon name="errorCircle" size={18} strokeWidth={2.2} color="error.main" />
                  <Box component="span" sx={{ fontSize: 13, fontWeight: 600, color: 'error.main' }}>{f.title}</Box>
                </Box>
                {f.explanation && <Box component="span" sx={{ fontSize: 12, lineHeight: 1.5 }}><b>Likely cause:</b> {f.explanation}</Box>}
                <Box component="pre" sx={{ m: 0, p: '10px 0', bgcolor: 'terminal.bg', color: 'terminal.text', borderRadius: '8px', fontFamily: MONO_STACK, fontSize: 12, lineHeight: 1.55, whiteSpace: 'pre', overflow: 'hidden' }}>
                  {f.log_excerpt.map((l) => (
                    <Box key={l.line} sx={{ px: '10px', color: LINE[l.level] || 'terminal.text', bgcolor: l.level === 'error' ? 'terminal.errorRow' : 'transparent' }}>
                      <Box component="span" sx={{ color: 'terminal.lineNumber' }}>{`${l.line}  `}</Box>{l.message}
                    </Box>
                  ))}
                </Box>
              </Panel>
              <Panel
                variant="card"
                headerSx={cardHeadSx}
                title="GPU memory during the run"
                actions={u && (
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: '12px', fontSize: 12 }}>
                    <span><Box component="span" sx={dot('primary.main')} />Allocated</span>
                    {limit != null && <Box component="span" sx={{ color: 'text.secondary' }}>{`- - ${limit} GB limit`}</Box>}
                  </Box>
                )}
              >
                {u ? (
                  <XYChart
                    look="card"
                    series={[{ id: 'gpu', label: 'Allocated', points }]}
                    legend={false}
                    yDomain={axis.domain}
                    yTicks={axis.ticks}
                    xDomain={u.steps_total ? [0, u.steps_total] : undefined}
                    refLines={limit != null ? [{ y: limit, label: `${limit} GB limit` }] : []}
                    yFormat={(v) => `${v} GB`}
                    xTicks={u.markers.map((m) => ({ value: m.step, label: m.label, anchor: 'middle' }))}
                    ariaLabel="GPU memory by step, with the device limit"
                  />
                ) : <Box component="span" sx={lab}>{usage.error || 'No resource samples.'}</Box>}
              </Panel>
            </Box>
            <Box sx={grid}>
              <Panel variant="card" headerSx={cardHeadSx} title="Suggested fixes">
                {f.suggested_fixes.map((fix) => (
                  <Box key={fix.id} sx={{ display: 'flex', alignItems: 'center', gap: '12px', p: '9px 11px', border: 1, borderColor: 'divider', borderRadius: '8px', fontSize: 12 }}>
                    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '2px', flexGrow: 1 }}>
                      <Box component="span" sx={{ fontWeight: 600 }}>{fix.title}</Box>
                      <Box component="span" sx={lab}>{fix.description}</Box>
                    </Box>
                    <Can action="write" what="apply a fix"><Button variant="outlined" disabled={action.busy} onClick={() => applyFix(fix)} sx={{ height: 26, minHeight: 26, fontSize: 12 }}>
                      {FIX_BUTTON[fix.action] || fix.action}
                    </Button></Can>
                  </Box>
                ))}
              </Panel>
              <Panel variant="card" headerSx={cardHeadSx} title="Machine at failure">
                <Box sx={{ display: 'grid', gridTemplateColumns: 'auto 1fr', gap: '6px 14px', fontSize: 12 }}>
                  {f.machine.length === 0 && <Box component="span" sx={lab}>Not recorded for this run.</Box>}
                  {f.machine.map((m) => [
                    <Box key={`${m.label}-k`} component="span" sx={lab}>{m.label}</Box>,
                    <span key={`${m.label}-v`}>{m.value}</span>,
                  ])}
                </Box>
                {f.settings_note && <Box component="span" sx={lab}>{f.settings_note}</Box>}
              </Panel>
            </Box>
          </>
        )}
      </Box>
    </Box>
  );
}
