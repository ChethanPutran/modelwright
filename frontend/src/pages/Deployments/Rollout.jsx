// Staged rollout of a new model version onto a deployment (d21 "Rollout"): traffic split, stage plan, guardrails
// with automatic rollback, latency and errors per version; pause, roll back or promote to the next stage. Without a
// rollout the same toolbar picks the strategy and starts one for the deployment's candidate version.
import { useCallback, useState } from 'react';
import { Alert, Box, Button, Typography } from '@mui/material';
import { useParams } from 'react-router-dom';
import { Panel, SegmentedControl, StatTile, ToolbarActions, designTileSx, useConfirm } from '../../components/ui';
import PageHeading from '../../components/ui/PageHeading';
import LineChart from '../../components/ui/LineChart';
import ChartLegend from '../../components/ui/ChartLegend';
import { useApiData } from '../../hooks/useApiData';
import { runAction } from '../../utils/plannedAction';
import { chartPoints, shortDeploymentId } from '../../utils/metricFormat';
import { controlRollout, getDeployment, getRollout, getRolloutMetrics, listRollouts, startRollout } from './api';
import { deploymentTitle } from './format';
import Can from '../../components/ui/Can.jsx';

// RolloutCreate.strategy values and their names.
const STRATEGIES = [{ id: 'canary', label: 'Canary' }, { id: 'ab', label: 'A/B' }, { id: 'blue_green', label: 'Blue-green' }];
const GUARD = {
  passing: { text: '● Passing', color: 'success.main' },
  watching: { text: '▲ Watching', color: 'warning.main' },
  failing: { text: '▲ Failing', color: 'error.main' },
};

const clock = (iso) => new Date(iso).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' });
// 80 -> "1 h 20 m", 120 -> "2 h", 45 -> "45 m".
const minutesText = (m) => {
  const h = Math.floor(m / 60);
  const r = Math.round(m % 60);
  return [h ? `${h} h` : null, r ? `${r} m` : null].filter(Boolean).join(' ') || '0 m';
};

const stageText = (st, i, stages) => {
  if (st.status === 'current') {
    return `● Now${st.elapsed_minutes != null ? ` · ${minutesText(st.elapsed_minutes)} of ${minutesText(st.soak_minutes)}` : ''}`;
  }
  if (st.status === 'done') return 'Done';
  if (st.status === 'stopped') return st.note || 'Stopped';
  if (st.note) return st.note;
  const next = stages.findIndex((s) => s.status === 'current') + 1 === i;
  const soak = st.soak_minutes ? `${minutesText(st.soak_minutes)} soak` : 'final';
  return `${next ? 'Next · ' : ''}${soak}`;
};

// Clock labels every 30 min (or hour) from the start, each placed on the sample nearest to it; the last one "now".
const clockTicks = (points) => {
  if (points.length < 2) return [];
  const t0 = new Date(points[0].t).getTime();
  const t1 = new Date(points[points.length - 1].t).getTime();
  const step = (t1 - t0 > 3 * 3600000 ? 60 : 30) * 60000;
  const ticks = [];
  const nearest = (t) => points.reduce((best, p) => (
    Math.abs(new Date(p.t).getTime() - t) < Math.abs(new Date(best.t).getTime() - t) ? p : best), points[0]).t;
  for (let t = t0; t < t1 - step / 2; t += step) ticks.push({ t: nearest(t), label: clock(t) });
  return [...ticks, { t: points[points.length - 1].t, label: 'now' }];
};

function RolloutDetail({ rolloutId }) {
  const [notice, setNotice] = useState(null);
  const loader = useCallback(() => getRollout(rolloutId), [rolloutId]);
  const seriesLoader = useCallback(() => getRolloutMetrics(rolloutId, 'latency_p95_ms'), [rolloutId]);
  const { data, error, reload } = useApiData(loader);
  const series = useApiData(seriesLoader);

  const [confirm, confirmDialog] = useConfirm();
  const act = async (action, done) => {
    if (action === 'rollback' && !(await confirm({
      title: 'Roll back?', message: 'All traffic returns to the baseline version.', confirmLabel: 'Roll Back', destructive: true,
    }))) return;
    setNotice(await runAction(() => controlRollout(rolloutId, action), done));
    reload();
  };

  const s = data?.summary;
  const live = s && (s.status === 'running' || s.status === 'paused');
  const toolbar = (
    <ToolbarActions>
      {s && (
        <SegmentedControl variant="pill" ariaLabel="Strategy" value={s.strategy} options={STRATEGIES}
                          onChange={() => setNotice({ severity: 'info', text: 'The strategy is chosen when a rollout starts.' })} />
      )}
      {live && (s.status === 'paused'
        ? <Can action="deploy" what="change a rollout"><Button variant="outlined" onClick={() => act('resume', 'Rollout resumed.')}>Resume</Button></Can>
        : <Can action="deploy" what="change a rollout"><Button variant="outlined" onClick={() => act('pause', 'Rollout paused.')}>Pause</Button></Can>)}
      {live && <Can action="deploy" what="change a rollout"><Button variant="outlined" sx={{ color: 'error.main' }} onClick={() => act('rollback', 'Rolled back.')}>Roll Back</Button></Can>}
      {live && data.next_action && (
        <Can action="deploy" what="change a rollout"><Button variant="contained" onClick={() => act('promote', 'Promoted to the next stage.')}>
          {data.next_action === 'complete' ? 'Complete Rollout' : `Promote to ${data.next_percent}%`}
        </Button></Can>
      )}
      {confirmDialog}
    </ToolbarActions>
  );
  if (error) return <>{toolbar}<Alert severity="error">{error}</Alert></>;
  if (!data) return toolbar;
  const base = `v${s.baseline_version}`;
  const cand = `v${s.candidate_version}`;
  const lines = series.data
    ? [{ key: 'baseline', label: base, points: chartPoints(series.data.baseline), color: 'primary.main' },
      { key: 'candidate', label: cand, points: chartPoints(series.data.candidate), color: 'orange.main' }]
    : [];
  const top = Math.max(50, Math.ceil(Math.max(0, ...lines.flatMap((l) => l.points.map((p) => p.value))) * 1.5 / 50) * 50);

  return (
    // The design's content padding is 16 px at the top, 2 px less than the shell's.
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px', minWidth: 0, mt: '-2px', lineHeight: 'normal' }}>
      {toolbar}
      <PageHeading
        title={`Rollout · ${s.model_name} ${cand} → ${shortDeploymentId(s.deployment_id)}`}
        subtitle={`Started ${clock(s.started_at)}${s.started_by ? ` by ${s.started_by}` : ''} · replaces ${base}`}
      />
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}

      <Panel variant="card" title="Traffic split" actions={(
        <Box sx={{ '& span': { fontSize: '12px !important' }, '& > .MuiBox-root': { gap: '10px' } }}>
          <ChartLegend series={[
            { label: `${cand} ${s.candidate_percent}%`, color: 'orange.main' },
            { label: `${base} ${100 - s.candidate_percent}%`, color: 'primary.main' },
          ]} />
        </Box>
      )}>
        <Box sx={{ display: 'flex', height: 12, borderRadius: '6px', overflow: 'hidden', gap: '2px' }}
             role="img" aria-label={`${cand} ${s.candidate_percent}%, ${base} ${100 - s.candidate_percent}%`}>
          <Box sx={{ width: `${s.candidate_percent}%`, bgcolor: 'orange.main' }} />
          <Box sx={{ flexGrow: 1, bgcolor: 'primary.main' }} />
        </Box>
        <Box sx={{ display: 'flex', flexWrap: { xs: 'wrap', sm: 'nowrap' }, alignItems: { xs: 'stretch', sm: 'center' }, gap: 1, mt: '4px' }}>
          {data.stages.map((st, i) => {
            const current = st.status === 'current';
            return (
              <Box key={st.percent} sx={{
                flex: { xs: '1 1 40%', sm: '1 1 0' }, boxSizing: 'border-box', display: 'flex', flexDirection: 'column', gap: '3px', p: '8px 10px', borderRadius: '8px',
                border: current ? '2px solid' : '1px solid', borderColor: current ? 'orange.main' : 'divider',
                bgcolor: current ? 'chart.orangeTint' : 'background.paper',
              }}>
                <Typography sx={{ fontSize: 13, fontWeight: 600, lineHeight: 'normal' }}>{`${st.percent}%`}</Typography>
                <Typography component="span" sx={{ fontSize: 12, lineHeight: 'normal', color: current ? 'warning.main' : 'text.secondary' }}>
                  {stageText(st, i, data.stages)}
                </Typography>
              </Box>
            );
          })}
        </Box>
      </Panel>

      <Box sx={{ display: 'grid', gap: '14px', gridTemplateColumns: { xs: '1fr', lg: 'minmax(0, 1fr) minmax(0, 1.4fr)' } }}>
        <Panel variant="card" title="Guardrails">
          {data.guardrails.map((g) => (
            <Box key={g.metric} sx={{ display: 'flex', flexDirection: 'column', gap: '2px', p: '8px 10px', border: 1, borderColor: 'divider', borderRadius: '8px', fontSize: 12 }}>
              <Box sx={{ display: 'flex' }}>
                <Box component="span" sx={{ fontWeight: 600, flexGrow: 1 }}>{g.label}</Box>
                <Box component="span" sx={{ color: GUARD[g.status]?.color }}>{GUARD[g.status]?.text}</Box>
              </Box>
              <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>{g.detail}</Box>
            </Box>
          ))}
          <Box sx={{ p: '8px 10px', borderRadius: '8px', bgcolor: 'graph.noteBg', color: 'graph.noteText', fontSize: 12, lineHeight: 1.45 }}>
            {`Automatic rollback: if any guardrail fails for ${data.rollback_after_minutes} minutes, all traffic returns to ${base}${
              data.rollback_notifies_team ? ' and the team is notified.' : '.'}`}
          </Box>
        </Panel>
        <Panel variant="card" title="Latency p95"
               actions={<ChartLegend series={lines.map((l) => ({ label: l.label, color: l.color }))} />}>
          <LineChart unit=" ms" ariaLabel={`p95 latency of ${base} and ${cand} since the rollout started`} series={lines}
                     yMax={top} gridValues={[50, 100, 150].filter((g) => g <= top)} look="design" top={10}
                     left={40} width={460} height={180} legend={false}
                     xTicks={clockTicks(series.data?.baseline || [])} />
          <Box sx={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
            {data.tiles.map((t) => (
              <StatTile key={t.key} sx={designTileSx} valueSx={{ fontSize: 17 }} label={t.label} value={t.display} hint={t.detail} />
            ))}
          </Box>
        </Panel>
      </Box>
    </Box>
  );
}

// No rollout yet: choose the strategy and start one for the deployment's candidate version.
function StartRollout({ deploymentId, onStarted }) {
  const [strategy, setStrategy] = useState('canary');
  const [notice, setNotice] = useState(null);
  const loader = useCallback(() => getDeployment(deploymentId), [deploymentId]);
  const dep = useApiData(loader).data;
  const candidate = dep?.candidate_version;
  const start = async () => {
    setNotice(await runAction(() => startRollout(deploymentId, { candidate_version: candidate, strategy }), 'Rollout started.'));
    onStarted();
  };
  return (
    <>
      <ToolbarActions>
        <SegmentedControl variant="pill" ariaLabel="Strategy" value={strategy} onChange={setStrategy} options={STRATEGIES} />
        <Can action="deploy" what="start a rollout"><Button variant="contained" disabled={!candidate} onClick={start}>Start Rollout</Button></Can>
      </ToolbarActions>
      {dep && <PageHeading title={`Rollout · ${dep.summary.model_name || deploymentTitle(dep.summary)}`} subtitle={shortDeploymentId(deploymentId)} />}
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}
      <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>
        {candidate
          ? `No rollout yet. v${candidate} replaces v${dep.summary.model_version} in stages once you start.`
          : 'No newer registered version to roll out.'}
      </Typography>
    </>
  );
}

export default function Rollout() {
  const { deploymentId, rolloutId } = useParams();
  const loader = useCallback(() => listRollouts(deploymentId), [deploymentId]);
  const list = useApiData(loader);
  const selected = rolloutId || list.data?.items?.[0]?.rollout_id || null;

  return (
    <Box sx={{ minWidth: 0 }}>
      {list.error && <Alert severity="error">{list.error}</Alert>}
      {selected && <RolloutDetail key={selected} rolloutId={selected} />}
      {!selected && list.data && <StartRollout deploymentId={deploymentId} onStarted={list.reload} />}
    </Box>
  );
}
