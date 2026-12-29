// Monitoring of one deployment (d21 "Monitoring"): traffic tiles, latency, predicted classes against the training
// data, input drift, alerts and alert rules, over a time window.
import { useCallback, useState } from 'react';
import {
  Alert, Box, Button, Link, Table, TableBody, TableCell, TableHead, TableRow, Typography,
} from '@mui/material';
import { useNavigate, useParams } from 'react-router-dom';
import { DesignIcon, Panel, SegmentedControl, StatTile, ToolbarActions, designTileSx } from '../../components/ui';
import { COMPACT_TABLE_SX } from '../../components/ui/tableStyles';
import PageHeading from '../../components/ui/PageHeading';
import LineChart from '../../components/ui/LineChart';
import BarChart from '../../components/ui/BarChart';
import ChartLegend from '../../components/ui/ChartLegend';
import { useApiData } from '../../hooks/useApiData';
import usePolling from '../../hooks/usePolling';
import { formatTime } from '../../utils/format';
import { chartPoints, formatPercent, keyLabel, shortDeploymentId } from '../../utils/metricFormat';
import ProjectEmptyScreen from '../../components/ProjectEmptyScreen';
import { getDeployment, getMonitoring, listAlerts, listDeployments } from './api';
import { deploymentTitle, replicaLine } from './format';
import AlertRulesDialog from './AlertRulesDialog';

// The `window` values of GET .../metrics (its query parameter in the contract).
const WINDOWS = ['1h', '24h', '7d', '30d'];
const LOOK_AGAIN_MS = 5000; // traffic, drift and alerts change while the screen is open
const spanLabel = (w) => w.replace(/(\d+)/, '$1 ');

const STATUS = {
  good: { mark: '●', label: 'Good', color: 'success.main' },
  warning: { mark: '▲', label: 'Warning', color: 'warning.main' },
  critical: { mark: '▲', label: 'Critical', color: 'error.main' },
};
const statusText = (status, detail) => {
  const st = STATUS[status];
  return st ? `${st.mark} ${[st.label, detail].filter(Boolean).join(', ')}` : detail;
};

const hm = (iso) => new Date(iso).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' });
const dayWord = (iso, now = new Date()) => {
  const d = new Date(iso);
  const days = Math.round((new Date(now.toDateString()) - new Date(d.toDateString())) / 86400000);
  if (days === 0) return 'Today';
  if (days === 1) return 'Yesterday';
  return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short' });
};
// "Today 09:12 · open", "Today 14:21 · lasted 9 min", "Yesterday 22:03 · resolved".
const alertWhen = (a) => {
  if (a.status === 'open' || !a.resolved_at) return `${dayWord(a.started_at)} ${hm(a.started_at)} · open`;
  const minutes = Math.round((new Date(a.resolved_at) - new Date(a.started_at)) / 60000);
  const how = minutes >= 1 && minutes < 60 ? `lasted ${minutes} min` : 'resolved';
  return `${dayWord(a.resolved_at)} ${hm(a.resolved_at)} · ${how}`;
};

// Gridlines at round steps below the axis top (50, 100, 150 ms under 160).
const gridSteps = (top) => {
  const step = top > 100 ? 50 : top > 40 ? 20 : 10;
  return Array.from({ length: Math.floor(top / step) }, (_, i) => (i + 1) * step);
};

// Labels every quarter of the window, the last one "now".
const timeTicks = (points) => {
  if (points.length < 2) return [];
  const last = points.length - 1;
  const every = Math.max(1, Math.round(last / 4));
  const picks = [];
  for (let i = 0; i < last - every / 2; i += every) picks.push(i);
  return [...picks.map((i) => ({ t: points[i].t, label: hm(points[i].t) })), { t: points[last].t, label: 'now' }];
};

const Banner = ({ m, onLink }) => (
  <Box sx={{
    display: 'flex', flexWrap: { xs: 'wrap', sm: 'nowrap' }, alignItems: 'center', gap: '10px', p: '10px 12px', borderRadius: '8px', fontSize: 12,
    bgcolor: 'graph.noteBg', color: 'graph.noteText',
  }}>
    <DesignIcon name="warningTriangle" size={16} strokeWidth={2} color="warning.main" />
    <Box component="span" sx={{ flex: { xs: '1 1 200px', sm: '1 1 auto' } }}>
      {m.banner_severity && <b>{`${keyLabel(m.banner_severity)}:`}</b>} {m.banner}
    </Box>
    {m.banner_link && (
      <Link component="button" onClick={onLink} sx={{ color: 'inherit', textDecorationColor: 'inherit', fontSize: 12 }}>
        {m.banner_link.label}
      </Link>
    )}
  </Box>
);

export default function Monitoring() {
  const navigate = useNavigate();
  const { deploymentId } = useParams();
  const [span, setSpan] = useState('24h');
  const [rulesOpen, setRulesOpen] = useState(false);
  const depLoader = useCallback(() => getDeployment(deploymentId), [deploymentId]);
  const metricsLoader = useCallback(() => getMonitoring(deploymentId, span), [deploymentId, span]);
  const alertsLoader = useCallback(() => listAlerts(deploymentId), [deploymentId]);
  const dep = useApiData(depLoader);
  // The sidebar opens "latest"; with no deployment yet there is nothing to monitor, which is not an error.
  const deployments = useApiData(listDeployments, deploymentId === 'latest' ? 'monitoring|deployments' : null);
  const metrics = useApiData(metricsLoader);
  const alerts = useApiData(alertsLoader);
  const refresh = () => { metrics.reload(); alerts.reload(); };
  usePolling(refresh, { busy: false, fastMs: LOOK_AGAIN_MS, idleMs: LOOK_AGAIN_MS });
  const m = metrics.data;
  const s = dep.data?.summary;
  const p50 = chartPoints(m?.latency_p50);
  const p95 = chartPoints(m?.latency_p95);
  // The axis top: 10 % above the largest value, rounded up to 10 (140 ms -> 160 ms).
  const latencyTop = Math.max(10, Math.ceil((Math.max(0, ...[...p50, ...p95].map((p) => p.value)) * 1.1) / 10) * 10);
  const classes = m?.classes || [];
  // The class whose share moved most gets its current share written above its bar.
  const moved = classes.reduce((best, c, i) => (Math.abs(c.current - c.reference) > Math.abs((classes[best]?.current ?? 0) - (classes[best]?.reference ?? 0)) ? i : best), 0);
  const classSeries = [
    { label: 'Training', color: 'home.faint', values: classes.map((c) => c.reference), display: classes.map((c) => formatPercent(c.reference, 0)) },
    { label: `Last ${spanLabel(m?.window || span)}`, color: 'primary.main', values: classes.map((c) => c.current), display: classes.map((c) => formatPercent(c.current, 0)) },
  ];
  const latencySeries = [
    { key: 'p50', label: 'p50', points: p50, color: 'primary.main' },
    { key: 'p95', label: 'p95', points: p95, color: 'orange.main' },
  ];
  const link = m?.banner_link;

  if (deploymentId === 'latest' && Array.isArray(deployments.data) && deployments.data.length === 0) {
    return <ProjectEmptyScreen area="deployments" title="Monitoring" />;
  }

  return (
    // The design's content padding is 16 px at the top, 2 px less than the shell's.
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px', minWidth: 0, mt: '-2px', lineHeight: 'normal' }}>
      <ToolbarActions>
        <SegmentedControl variant="pill" ariaLabel="Window" value={span} onChange={setSpan}
                          options={WINDOWS.map((w) => ({ id: w, label: spanLabel(w) }))} />
        <Button variant="outlined" onClick={() => navigate(`/deployments/${encodeURIComponent(deploymentId)}`)}>Deployment</Button>
        <Button variant="outlined" onClick={() => setRulesOpen(true)}>Alert Rules…</Button>
      </ToolbarActions>

      <PageHeading
        title={s ? `Monitoring · ${deploymentTitle(s)}` : 'Monitoring'}
        subtitle={s ? `${shortDeploymentId(s.deployment_id)} · ${replicaLine(s)}` : ''}
      />
      {(dep.error || metrics.error) && <Alert severity="error">{dep.error || metrics.error}</Alert>}
      {m?.banner && <Banner m={m} onLink={() => navigate(`/evaluation/${encodeURIComponent(link.evaluation_report_id)}`)} />}

      {m && (
        <>
          <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: '10px' }}>
            {m.tiles.map((t) => (
              <StatTile key={t.key} sx={designTileSx} label={t.label} value={t.display}
                        hint={t.status
                          ? <Box component="span" sx={{ color: STATUS[t.status]?.color }}>{statusText(t.status, t.detail)}</Box>
                          : t.detail} />
            ))}
          </Box>

          <Box sx={{ display: 'grid', gap: '14px', gridTemplateColumns: { xs: '1fr', lg: 'minmax(0, 1fr) minmax(0, 1fr)' } }}>
            <Panel variant="card" title="Latency"
                   actions={<ChartLegend series={latencySeries.map((x) => ({ label: x.label, color: x.color }))} />}>
              <LineChart unit=" ms" ariaLabel={`Latency p50 and p95 over ${spanLabel(m.window)}`} yMax={latencyTop}
                         gridValues={gridSteps(latencyTop)} look="design" top={10} left={40}
                         xTicks={timeTicks(m.latency_p50 || [])} legend={false} series={latencySeries} />
            </Panel>
            <Panel variant="card" title="Predicted classes" actions={<ChartLegend series={classSeries} />}>
              {classes.length
                ? <BarChart categories={classes.map((c) => c.short_label || c.label)} series={classSeries} height={170} vbHeight={170}
                            bottomPad={24} baseline={[20, 410]} slot={76} firstCenter={50} barWidth={26} barGap={4} rx={4} unitPx={260}
                            valueLabels={classes.map((c, i) => (i === moved ? formatPercent(c.current, 0) : ''))}
                            ariaLabel="Share of predictions per class compared with the training data" />
                : <Typography variant="body2" sx={{
                color: "text.secondary"
              }}>Class shares apply to classifiers only.</Typography>}
            </Panel>
          </Box>

          <Box sx={{ display: 'grid', gap: '14px', alignItems: 'start', gridTemplateColumns: { xs: '1fr', lg: 'minmax(0, 1.2fr) minmax(0, 1fr)' } }}>
            <Panel variant="card" title="Input drift" sx={{ pb: '6px' }}>
              <Table size="small" aria-label="Input drift" sx={COMPACT_TABLE_SX}>
                <TableHead>
                  <TableRow>
                    <TableCell>Input</TableCell>
                    <TableCell>Measure</TableCell>
                    <TableCell align="right">Score</TableCell>
                    <TableCell>Status</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {m.drift.map((d) => (
                    <TableRow key={d.input}>
                      <TableCell>{d.input}</TableCell>
                      <TableCell sx={{ fontSize: 12, color: 'text.secondary' }}>{d.measure.toUpperCase()}</TableCell>
                      <TableCell align="right" sx={{ fontVariantNumeric: 'tabular-nums' }}>{d.score}</TableCell>
                      <TableCell sx={{ color: STATUS[d.status]?.color }} title={d.since ? `since ${formatTime(d.since)}` : undefined}>
                        {statusText(d.status)}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </Panel>
            <Panel variant="card" title="Alerts">
              {(alerts.data?.items || []).length === 0 && <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>No alerts.</Typography>}
              {(alerts.data?.items || []).map((a) => {
                const open = a.status === 'open';
                return (
                  <Box key={a.alert_id} sx={{ display: 'flex', gap: 1, fontSize: 12, lineHeight: 1.4 }}>
                    <Box component="span" sx={{ width: 14, flexShrink: 0, color: open ? STATUS[a.severity === 'critical' ? 'critical' : 'warning'].color : 'success.main' }}>
                      {open ? '▲' : '●'}
                    </Box>
                    <Box sx={{ display: 'flex', flexDirection: 'column' }}>
                      <span>{a.message}</span>
                      <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>{alertWhen(a)}</Box>
                    </Box>
                  </Box>
                );
              })}
            </Panel>
          </Box>
        </>
      )}
      <AlertRulesDialog deploymentId={deploymentId} open={rulesOpen} onClose={() => setRulesOpen(false)} />
    </Box>
  );
}
