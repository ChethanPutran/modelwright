// Project overview (d21 "Overview"): the project's figures, the headline metric by run, the production model, recent
// runs and the activity feed. Data from GET /projects/{id}, /projects/{id}/overview and /activity.
import { useCallback, useState } from 'react';
import {
  Alert, Box, Button, Link, Table, TableBody, TableCell, TableHead, TableRow, Typography,
} from '@mui/material';
import { Link as RouterLink, useNavigate } from 'react-router-dom';
import { DesignIcon, Panel, StatTile, StatusDot } from '../../components/ui';
import PageHeading from '../../components/ui/PageHeading';
import SegmentedControl from '../../components/ui/SegmentedControl';
import InitialsAvatar from '../../components/ui/InitialsAvatar';
import { useApiData } from '../../hooks/useApiData';
import { getProjectId } from '../../services/project';
import { formatBytes, formatFeedTime, formatSpan } from '../../utils/format';
import { formatMetric } from '../../utils/metricFormat';
import { getOverview, getProject, listActivity } from './api';
import RunMetricChart from './RunMetricChart';
import CommentsPanel from '../../components/collaboration/CommentsPanel';
import NotePanel from '../../components/collaboration/NotePanel';
import { COMPACT_TABLE_SX } from '../../components/ui/tableStyles';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { ShareOutlined } from '@mui/icons-material';

const VIEWS = [{ id: 'overview', label: 'Overview' }, { id: 'activity', label: 'Activity' }, { id: 'notes', label: 'Notes' }];
const CARD = { headerSx: { pt: '14px', pb: '10px' }, bodySx: { pb: '14px' } };
const linkSx = { fontSize: 12, color: 'primary.dark', textDecoration: 'none' };
const dayMonth = (iso) => (iso ? new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' }) : '');
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

const CardLink = ({ to, children }) => <Link component={RouterLink} to={to} sx={linkSx}>{children}</Link>;

function ProductionModel({ card }) {
  const mv = card.model_version;
  const dep = card.deployment;
  const rows = [
    ...card.metrics.map((m) => [m.label, formatMetric(m.value)]),
    dep && ['Deployed', <StatusDot key="d" tone={dep.health === 'healthy' ? 'success' : 'warning'}
      label={`${dep.health[0].toUpperCase()}${dep.health.slice(1)}, ${plural(dep.replicas, 'replica')}`}
      sx={{ fontWeight: 400, gap: '5px', verticalAlign: 'top', lineHeight: 'normal' }} />],
    dep?.requests_24h != null && ['Requests, 24 h', dep.requests_24h.toLocaleString()],
  ].filter(Boolean);
  return (
    <>
      <Box sx={{ display: 'flex', gap: '12px', alignItems: 'center' }}>
        <Box sx={{ width: 44, height: 44, borderRadius: '10px', bgcolor: 'background.tint', display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'primary.main' }}>
          <DesignIcon name="models" size={22} />
        </Box>
        <Box sx={{ display: 'flex', flexDirection: 'column' }}>
          <Typography sx={{ fontSize: 13, fontWeight: 600 }}>{`${mv.name} v${mv.version}`}</Typography>
          <Typography variant="caption">{[mv.description, mv.size_bytes != null && `${(mv.size_bytes / 2 ** 20).toFixed(1)} MB`].filter(Boolean).join(' · ')}</Typography>
        </Box>
      </Box>
      <Box sx={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px 12px', fontSize: 12, lineHeight: 'normal' }}>
        {rows.map(([label, value]) => [
          <Typography key={`${label}-l`} variant="caption">{label}</Typography>,
          <Box key={`${label}-v`} component="span">{value}</Box>,
        ])}
      </Box>
      <Box sx={{ display: 'flex', gap: 1 }}>
        <Button variant="outlined" component={RouterLink} to="/evaluation" disabled={!card.evaluation_report_uri}>Evaluation report</Button>
        <Button variant="outlined" component={RouterLink} to={dep ? `/deployments/${dep.deployment_id}/monitoring` : '/deployments'}>Monitoring</Button>
      </Box>
    </>
  );
}

function ActivityFeed({ items }) {
  if (!items.length) return (
    <Typography variant="body2" sx={{
      color: "text.secondary"
    }}>Nothing has happened in this project yet.</Typography>
  );
  return items.map((e) => (
    <Box key={e.id} className="feed" sx={{ display: 'flex', gap: '10px', fontSize: 12, lineHeight: 1.4 }}>
      <InitialsAvatar name={e.actor?.name || 'System'} id={e.actor?.user_id} initials={e.actor?.initials} size={24} muted={!e.actor} />
      <Box sx={{ display: 'flex', flexDirection: 'column' }}>
        <span>{e.text}</span>
        <Typography variant="caption" sx={{ lineHeight: 1.4 }}>{formatFeedTime(e.created_at)}</Typography>
      </Box>
    </Box>
  ));
}

function RecentRuns({ runs, metricLabel }) {
  return (
    <Table size="small" aria-label="Recent runs" sx={COMPACT_TABLE_SX}>
      <TableHead>
        <TableRow>
          <TableCell>Run</TableCell>
          <TableCell>Pipeline</TableCell>
          <TableCell>Status</TableCell>
          <TableCell align="right">{metricLabel || 'Metric'}</TableCell>
          <TableCell align="right">Duration</TableCell>
        </TableRow>
      </TableHead>
      <TableBody>
        {runs.map((r) => (
          <TableRow key={r.execution_id}>
            <TableCell><CardLink to="/dashboard?tab=runs">{`#${r.run_number}`}</CardLink></TableCell>
            <TableCell>{r.pipeline_name}</TableCell>
            <TableCell><StatusDot status={r.status} sx={{ fontWeight: 400, gap: '5px', lineHeight: 'normal', verticalAlign: 'top' }} /></TableCell>
            <TableCell align="right">{r.metric_value == null ? '—' : formatMetric(r.metric_value)}</TableCell>
            <TableCell align="right">{formatSpan(r.duration_seconds)}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

export default function Overview() {
  const navigate = useNavigate();
  const [view, setView] = useState('overview');
  const projectId = getProjectId();
  const projectLoader = useCallback(() => getProject(projectId), [projectId]);
  const overviewLoader = useCallback(() => getOverview(projectId), [projectId]);
  const project = useApiData(projectLoader);
  const overview = useApiData(overviewLoader);
  const activity = useApiData(listActivity);
  const p = project.data;
  const o = overview.data;
  const feed = activity.data?.items || [];

  const subtitle = p ? [p.description, `created ${dayMonth(p.created_at)}`, plural(p.member_count, 'member')].filter(Boolean).join(' · ') : '';
  const best = o?.best_metric;

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2, '& .MuiTypography-root': { lineHeight: 'normal' }, '& .MuiButton-root': { height: 28 }, '& .feed .MuiTypography-root': { lineHeight: 1.4 } }}>
      <PageHeading title={p?.name || 'Overview'} subtitle={subtitle}>
        <SegmentedControl variant="pill" ariaLabel="View" options={VIEWS} value={view} onChange={setView} />
        <ActionButton icon={ShareOutlined} label="Share…" onClick={() => navigate('/access')}/>
        <Button variant="contained" component={RouterLink} to="/dashboard?tab=builder" sx={{ px: '14px', whiteSpace: 'nowrap' }}>Run Pipeline</Button>
      </PageHeading>
      {(overview.error || project.error) && <Alert severity="error">{overview.error || project.error}</Alert>}

      {view === 'activity' && <Panel title="Activity" {...CARD} bodySx={{ ...CARD.bodySx, display: 'flex', flexDirection: 'column', gap: '10px' }}><ActivityFeed items={feed} /></Panel>}
      {view === 'notes' && (
        <>
          <Panel title="Notes" {...CARD}>
            <NotePanel target={{ kind: 'project', id: projectId }} readOnly={p?.role === 'viewer'} emptyText="No notes for this project yet." />
          </Panel>
          <Panel title="Comments" {...CARD}>
            <CommentsPanel target={{ kind: 'project', id: projectId }} />
          </Panel>
        </>
      )}

      {view === 'overview' && o && (
        <>
          <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: '10px', '& > *': { flex: '1 1 140px' } }}>
            <StatTile sx={{ p: '10px 12px', borderRadius: '8px' }} label="Runs" value={o.runs.total}
              hint={`${o.runs.completed} completed · ${o.runs.running} running · ${o.runs.failed} failed`} />
            {best && (
              <StatTile sx={{ p: '10px 12px', borderRadius: '8px' }} label={best.label} value={formatMetric(best.value)}
                hint={[`run #${best.run_number}`, best.delta != null && `+${formatMetric(best.delta)} on run #${best.delta_vs_run_number}`].filter(Boolean).join(' · ')} />
            )}
            {o.models && (
              <StatTile sx={{ p: '10px 12px', borderRadius: '8px' }} label="Models registered" value={o.models.registered}
                hint={`${o.models.in_production} in production`} />
            )}
            {o.gpu_hours_month != null && (
              <StatTile sx={{ p: '10px 12px', borderRadius: '8px' }} label="GPU hours, this month" value={`${o.gpu_hours_month} h`}
                hint={o.gpu_hours_budget != null ? `of ${o.gpu_hours_budget} h budget` : 'no budget set'} />
            )}
            <StatTile sx={{ p: '10px 12px', borderRadius: '8px' }} label="Storage" value={formatBytes(o.storage_bytes)}
              hint={plural(o.artifact_count, 'artifact')} />
          </Box>

          <Box sx={{ display: 'grid', gridTemplateColumns: { xs: 'minmax(0, 1fr)', sm: 'minmax(0, 1.4fr) minmax(0, 1fr)' }, gap: '14px' }}>
            <Panel title={`${o.metric_label || 'Headline metric'} by run`}
              actions={<CardLink to="/compare">Compare runs</CardLink>} {...CARD} bodySx={{ pb: '16px' }}>
              <RunMetricChart points={o.metric_series} bestRun={best?.run_number} label={o.metric_label} />
            </Panel>
            <Panel title="Production model" actions={<CardLink to="/models">Registry</CardLink>} {...CARD}
              bodySx={{ ...CARD.bodySx, display: 'flex', flexDirection: 'column', gap: '10px' }}>
              {o.production_model
                ? <ProductionModel card={o.production_model} />
                : <Typography variant="body2" sx={{
                color: "text.secondary"
              }}>No model in production yet.</Typography>}
            </Panel>
          </Box>

          <Box sx={{ display: 'grid', gridTemplateColumns: { xs: 'minmax(0, 1fr)', sm: 'minmax(0, 1.4fr) minmax(0, 1fr)' }, gap: '14px' }}>
            <Panel title="Recent runs" actions={<CardLink to="/dashboard?tab=runs">All runs</CardLink>} {...CARD} bodySx={{ pb: '6px' }}>
              {o.recent_runs.length
                ? <RecentRuns runs={o.recent_runs} metricLabel={o.metric_short_label} />
                : <Typography variant="body2" sx={{
                color: "text.secondary"
              }}>No runs yet. Build a pipeline on the canvas and run it.</Typography>}
            </Panel>
            <Panel title="Activity" {...CARD} bodySx={{ ...CARD.bodySx, display: 'flex', flexDirection: 'column', gap: '10px' }}>
              <ActivityFeed items={feed} />
            </Panel>
          </Box>
        </>
      )}
    </Box>
  );
}
