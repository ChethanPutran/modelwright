// Federated training (d21 "Federated", /federated): a job's sites, global accuracy by round, each site's
// contribution to the latest round, and its federated settings in the side pane; pause and stop.
import { useEffect, useState } from 'react';
import { Alert, Box, Button, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow } from '@mui/material';
import { DesignIcon, Panel, StatusDot, cardTableSx, cardHeadSx } from '../../components/ui';
import ActionNotice from '../../components/ui/ActionNotice';
import PageHeading from '../../components/ui/PageHeading';
import ToolbarSelect from '../../components/ui/ToolbarSelect';
import XYChart from '../../components/ui/XYChart';
import useApiData from '../../hooks/useApiData';
import usePlannedAction from '../../hooks/usePlannedAction';
import { formatAgo } from '../../utils/format';
import { controlJob, createJob, getContributions, getJob, getOptions, getRounds, listJobs, saveSettings } from './api';
import SettingsPanel from './SettingsPanel';

// Site and contribution states: tone colour, mark and label.
const SITE_STATUS = { connected: ['success.main', '●', 'Connected'], slow: ['warning.main', '▲', 'Slow link'], disconnected: ['error.main', '✕', 'Disconnected'] };
const CONTRIBUTION = { included: ['success.main', '●', 'Included'], included_late: ['warning.main', '▲', 'Included, late'], excluded: ['error.main', '✕', 'Excluded'] };
const LIVE = new Set(['running', 'paused', 'pending']);
const POLL_MS = 3000;
const lab = { fontSize: 12, color: 'text.secondary' };
const plural = (n, noun) => `${n} ${noun}${n === 1 ? '' : 's'}`;
const capital = (s) => s.charAt(0).toUpperCase() + s.slice(1);

/** Round ticks along the x axis: 1, every tenth round, and the last. */
const roundTicks = (total) => [1, ...Array.from({ length: Math.floor((total - 1) / 10) }, (_, i) => (i + 1) * 10).filter((r) => r < total - 10), total]
  .map((r) => ({ value: r, label: `round ${r}`, anchor: 'middle' }));

function SiteCard({ site, sampleNoun, now }) {
  const [color, mark, label] = SITE_STATUS[site.status];
  return (
    <Panel variant="card" headerSx={cardHeadSx} sx={{ gap: '6px' }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
        <DesignIcon name="hospital" size={16} color="primary.main" sx={{ flexShrink: 1 }} />
        <Box component="span" sx={{ fontSize: 13, fontWeight: 600, flexGrow: 1 }}>{site.name}</Box>
        <Box component="span" sx={{ fontSize: 12, color }}>{mark} {label}</Box>
      </Box>
      {site.location && <Box component="span" sx={lab}>{site.location}</Box>}
      <Box sx={{ display: 'grid', gridTemplateColumns: '1fr auto', gap: '3px 10px', fontSize: 12 }}>
        <Box component="span" sx={lab}>{`Local ${sampleNoun}`}</Box>
        <span>{site.local_samples.toLocaleString()}</span>
        {site.last_round != null && (
          <>
            <Box component="span" sx={lab}>Last round</Box>
            <span>{`round ${site.last_round}${site.last_seen_at ? ` · ${formatAgo(site.last_seen_at, now, { short: true })}` : ''}`}</span>
          </>
        )}
        {site.hardware && <><Box component="span" sx={lab}>Hardware</Box><span>{site.hardware}</span></>}
      </Box>
    </Panel>
  );
}

export default function Federated() {
  const jobs = useApiData(listJobs);
  const options = useApiData(getOptions);
  const [picked, setPicked] = useState(null);
  const jobId = picked || jobs.data?.[0]?.id || null;
  const job = useApiData(() => jobId && getJob(jobId), `fj|${jobId}`);
  const rounds = useApiData(() => jobId && getRounds(jobId), `fr|${jobId}`);
  const j = job.data;
  const round = j?.round;
  const contributions = useApiData(() => jobId && round && getContributions(jobId, round), `fc|${jobId}|${round}`);
  const action = usePlannedAction();

  // A live job changes between page loads: refresh it while it runs.
  const live = LIVE.has(j?.status);
  const { reload: reloadJob } = job;
  const { reload: reloadRounds } = rounds;
  const { reload: reloadContributions } = contributions;
  useEffect(() => {
    if (!live) return undefined;
    const timer = setInterval(() => { reloadJob(); reloadRounds(); reloadContributions(); }, POLL_MS);
    return () => clearInterval(timer);
  }, [live, reloadJob, reloadRounds, reloadContributions]);

  const start = async () => { if (await action.run(() => createJob({ name: `demo-${(jobs.data?.length || 0) + 1}`, site_count: 3 }), 'Federated job started.')) { jobs.reload(); setPicked(null); } };
  const act = async (name) => { if (await action.run(() => controlJob(jobId, name), `Federated job ${name === 'stop' ? 'stopped' : name === 'pause' ? 'paused' : 'resumed'}.`)) job.reload(); };
  const points = (rounds.data || []).filter((r) => r.global_accuracy != null).map((r) => ({ x: r.round, y: r.global_accuracy, tip: `Round ${r.round}: ${r.global_accuracy.toFixed(2)}` }));

  if (jobs.error) return <Alert severity="error">{jobs.error}</Alert>;
  if (!jobs.loading && !jobId) {
    return (
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '10px', alignItems: 'flex-start' }}>
        <PageHeading back={{ to: '/recipes', label: 'Recipes' }} />
        <Alert severity="info" sx={{ alignSelf: 'stretch' }}>No federated jobs in this project. A job trains one model over simulated sites; each site keeps its own data in this server&apos;s process.</Alert>
        <ActionNotice notice={action.notice} onClose={action.clear} />
        <Button variant="contained" disabled={action.busy} onClick={start}>Start a simulated job</Button>
      </Box>
    );
  }
  if (!j) return <LinearProgress />;

  const total = j.settings.rounds;
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px', mt: '-18px', mx: '-20px', px: '20px', lineHeight: 'normal' }}>
      <PageHeading
        back={{ to: '/recipes', label: 'Recipes' }}
        title={`Federated training · ${j.name}`}
        tag={j.preview ? 'PREVIEW' : undefined}
        subtitle={`${j.model_label} · ${plural(j.sites.length, j.site_noun || 'site')} · coordinator on ${j.coordinator}`}
      >
        {(jobs.data?.length || 0) > 1 && <ToolbarSelect ariaLabel="Federated job" value={jobId} onChange={setPicked} options={jobs.data.map((x) => ({ id: x.id, label: x.name }))} />}
        <StatusDot status={j.status} label={`${capital(j.status)} · round ${j.round} of ${total}`} sx={{ display: 'inline', fontWeight: 400, lineHeight: 'normal', '& > span': { display: 'inline-block', mr: '5px', verticalAlign: '1px' } }} />
        {LIVE.has(j.status) && (
          <>
            <Button variant="outlined" disabled={action.busy} onClick={() => act(j.status === 'paused' ? 'resume' : 'pause')}>{j.status === 'paused' ? 'Resume' : 'Pause'}</Button>
            <Button variant="outlined" disabled={action.busy} onClick={() => act('stop')}>Stop</Button>
          </>
        )}
      </PageHeading>
      <LinearProgress variant="determinate" value={(100 * j.round) / (total || 1)}
                      sx={{ mx: '-20px', mb: '2px', height: 3, bgcolor: 'divider', '& .MuiLinearProgress-bar': { transition: 'none' } }} />
      <ActionNotice notice={action.notice} onClose={action.clear} />
      {j.privacy_note && (
        <Box sx={{ display: 'flex', alignItems: 'center', gap: '10px', p: '10px 12px', borderRadius: '8px', bgcolor: 'background.tint', color: 'info.main', fontSize: 12 }}>
          <DesignIcon name="lock" size={16} strokeWidth={2} color="info.main" />
          <span>{j.privacy_note}</span>
        </Box>
      )}
      <Box sx={{ display: 'grid', gap: '12px', gridTemplateColumns: { xs: 'repeat(auto-fit, minmax(min(220px, 100%), 1fr))', lg: 'repeat(3, minmax(0, 1fr))' } }}>
        {j.sites.map((site) => <SiteCard key={site.id} site={site} sampleNoun={j.sample_noun || 'samples'} now={j.as_of ? Date.parse(j.as_of) : undefined} />)}
      </Box>
      <Panel variant="card" headerSx={cardHeadSx} title="Global model accuracy by round" actions={<Box component="span" sx={lab}>evaluated on each site&apos;s held-out split, weighted</Box>}>
        <XYChart look="card" width={820} height={170} pad={{ top: 10 }}
                 series={[{ id: 'acc', label: 'Global accuracy', labelLast: true, labelFormat: (v) => v.toFixed(2), points }]}
                 yDomain={[0.3, 0.95]} yTicks={[0.4, 0.6, 0.8]} yFormat={(v) => v.toFixed(1)}
                 xDomain={[1, total]} xTicks={roundTicks(total)}
                 ariaLabel="Global model accuracy by round" />
      </Panel>
      <Panel variant="card" headerSx={cardHeadSx} title={`Contribution by site, round ${j.round}`} sx={{ pb: '6px' }}>
        <Table aria-label="Contribution by site" sx={cardTableSx}>
          <TableHead>
            <TableRow>
              <TableCell>Site</TableCell>
              <TableCell align="right">Samples used</TableCell>
              <TableCell align="right">Weight</TableCell>
              <TableCell align="right">Local loss</TableCell>
              <TableCell align="right">Update norm</TableCell>
              <TableCell>Status</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {(contributions.data || []).map((c) => {
              const [color, mark, label] = CONTRIBUTION[c.status];
              return (
                <TableRow key={c.site_id}>
                  <TableCell>{c.site_name}</TableCell>
                  <TableCell align="right">{c.samples_used.toLocaleString()}</TableCell>
                  <TableCell align="right">{c.weight.toFixed(2)}</TableCell>
                  <TableCell align="right">{c.local_loss.toFixed(2)}</TableCell>
                  <TableCell align="right">{c.update_norm.toFixed(2)}</TableCell>
                  <TableCell sx={{ color }}>{mark} {c.late_by_seconds ? `${label} by ${Math.round(c.late_by_seconds / 60)} m` : label}</TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      </Panel>
      {options.data && <SettingsPanel key={jobId} job={j} options={options.data} busy={action.busy} onSave={async (s) => { if (await action.run(() => saveSettings(jobId, s), 'Settings saved; they apply from the next round.')) job.reload(); }} />}
    </Box>
  );
}
