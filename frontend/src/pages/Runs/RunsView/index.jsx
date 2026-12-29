// The Runs screen (?tab=runs): recent model runs in the list pane (All, Active, Failed), and the chosen run on the
// right: its headline figures, a metric chart by epoch and the step timeline. The list and the timeline are the real
// GET /pipelines/executions, every kind of run (data, training, evaluation, release, deployment), narrowed by the kind
// filter (?kind=, so another screen can link to its kind of run); the header facts (seed, commit, who started it) and the epoch and memory figures come
// from GET /pipelines/executions/{id} (RunDetail, d21), the chart from the run's stored metrics. A project without runs
// shows the Runs empty state (EmptyStates design) instead. A failed run links to its FailedRun screen. A run that a
// recipe configured names it under the heading (RunRecipe), with a re-run that keeps the same recipe revision.
import { useCallback, useEffect, useState } from 'react';
import { Alert, Box, Button, LinearProgress, MenuItem, Select } from '@mui/material';
import { Link as RouterLink, useSearchParams } from 'react-router-dom';
import { runLogsPath } from '../../../navigation/objectRoutes';
import ProjectEmptyScreen from '../../../components/ProjectEmptyScreen';
import { MasterList, SegmentedControl, StatTile, designTileSx, useConfirm } from '../../../components/ui';
import PageHeading from '../../../components/ui/PageHeading';
import DiscussionButton from '../../../components/collaboration/DiscussionButton';
import { jobDisplayStatus } from '../../../components/ui/status';
import useApiData from '../../../hooks/useApiData';
import { LIVE_RUN_STATES } from '../../../hooks/usePipelineRuns';
import useClock from '../../../hooks/useClock';
import { apiService } from '../../../services/api';
import { deleteRun, getMetrics, getPictures, getRun, getViews, listRuns, rerun } from '../api';
import { utcDate } from '../time';
import RunChart from './RunChart';
import RunSummaryTiles from './RunSummaryTiles';
import StepTable from './StepTable';
import { runScore, scoreHint } from './runScore';
import { runLine, trainingStep } from './runText';
import EmptyRunsArt from './EmptyRunsArt';
import RunPictures from './RunPictures.jsx';
import RunViews from './RunViews.jsx';
import RunRecipe from './RunRecipe';
import { hasKind, kindOptions } from './runKinds';
import { RERUN_SAME_RECIPE } from './runRecipe';
import LineageStrip from '../../../components/lineage/LineageStrip';
import Can from '../../../components/ui/Can.jsx';
import ActionButton from '../../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined } from '@mui/icons-material';

const FILTERS = [
  { id: 'all', label: 'All' },
  { id: 'active', label: 'Active' },
  { id: 'failed', label: 'Failed' },
];
// The empty screen's toolbar filter, as the EmptyStates design labels it (nothing to filter yet).
const EMPTY_FILTERS = [
  { id: 'all', label: 'All' },
  { id: 'active', label: 'Running' },
  { id: 'failed', label: 'Failed' },
];
const ACTIVE = new Set(['running', 'paused', 'pending']);
const KEEP = { all: () => true, active: (r) => ACTIVE.has(r.status), failed: (r) => r.status === 'failed' };
// The design's small list-pane filter: 11 px segments, 2 px 8 px.
const filterSx = { '& .MuiToggleButton-root': { px: '8px' } };
const RUN_POLL_MS = 2000;
const fixed3 = (v) => (typeof v === 'number' ? v.toFixed(3) : '—');
const last = (points) => (points?.length ? points[points.length - 1][1] : null);

// Runs are listed 50 at a time.
const RUNS_PAGE = 50;
const withDisplayStatus = (all) => all.map((r) => ({ ...r, status: jobDisplayStatus(r) }));

export default function RunsView({ onOpenInBuilder }) {
  const [params, setParams] = useSearchParams();
  const [filter, setFilter] = useState('all');
  // A paused run keeps status 'running' with control 'paused' (ISS-0254): show it as paused.
  // The list is fetched a page at a time: the newest RUNS_PAGE runs (refreshed as before), and the next page of older
  // ones each time the end of the list is reached. A run is listed once, whichever page brought it.
  const page = useApiData(() => listRuns(RUNS_PAGE).then(withDisplayStatus), 'runs');
  const [older, setOlder] = useState([]);
  const [exhausted, setExhausted] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const listed = page.data ? [...page.data, ...older.filter((o) => !page.data.some((r) => r.execution_id === o.execution_id))] : null;
  const runs = { ...page, data: listed };
  const listedCount = listed?.length ?? 0;
  const loadMoreRuns = useCallback(async () => {
    if (loadingMore || !listedCount) return;
    setLoadingMore(true);
    try {
      const next = withDisplayStatus(await listRuns(RUNS_PAGE, listedCount));
      setOlder((prev) => [...prev, ...next.filter((n) => !prev.some((p) => p.execution_id === n.execution_id))]);
      if (next.length < RUNS_PAGE) setExhausted(true);
    } finally {
      setLoadingMore(false);
    }
  }, [loadingMore, listedCount]);
  const moreRuns = listed && listed.length >= RUNS_PAGE && !exhausted ? { onMore: loadMoreRuns, busy: loadingMore } : null;
  const kind = params.get('kind') || 'all';
  const kinds = kindOptions(runs.data);
  const setKind = (next) => setParams((p) => {
    const n = new URLSearchParams(p);
    if (next === 'all') n.delete('kind'); else n.set('kind', next);
    n.delete('run');
    return n;
  }, { replace: true });
  const shown = (runs.data || []).filter(KEEP[filter]).filter(hasKind(kind));
  const chosenId = params.get('run') || shown[0]?.execution_id || null;
  const linkedStep = params.get('run') === chosenId ? params.get('step') : null; // a step a machine's history links to
  const run = (runs.data || []).find((r) => r.execution_id === chosenId) || null;
  const detail = useApiData(() => chosenId && getRun(chosenId), `run|${chosenId}`);
  const metrics = useApiData(() => chosenId && getMetrics(chosenId), `metrics|${chosenId}`);
  const pictures = useApiData(() => chosenId && getPictures(chosenId), `pictures|${chosenId}`);
  const views = useApiData(() => chosenId && getViews(chosenId), `views|${chosenId}`);
  const me = useApiData(() => apiService.getMe(), 'me');
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState(null);
  const [confirm, confirmDialog] = useConfirm();

  // A run that has not finished changes under the screen: refresh the list, the run and its metrics while one is live,
  // and while the run asked for (?run=, just started) is not in the list yet. The data on screen stays until the
  // refreshed data arrives, so nothing flickers.
  const runsLoaded = runs.data != null;
  const anyLive = (runs.data || []).some((r) => LIVE_RUN_STATES.has(r.status) || r.status === 'queued' || r.status === 'paused');
  const now = useClock(anyLive); // step times and the running timer are measured to it
  const waitingForRun = runsLoaded && Boolean(params.get('run')) && !run;
  const keepFresh = anyLive || waitingForRun;
  const { reload: reloadRuns } = runs;
  const { reload: reloadDetail } = detail;
  const { reload: reloadMetrics } = metrics;
  const { reload: reloadPictures } = pictures;
  const { reload: reloadViews } = views;
  useEffect(() => {
    if (!keepFresh) return undefined;
    const timer = setInterval(() => { reloadRuns(); reloadDetail(); reloadMetrics(); reloadPictures(); reloadViews(); }, RUN_POLL_MS);
    return () => clearInterval(timer);
  }, [keepFresh, reloadRuns, reloadDetail, reloadMetrics, reloadPictures, reloadViews]);

  const d = detail.data;
  // Loss, accuracy and the learning rate belong to a run that trains; the other kinds show what their steps did.
  const trains = (run?.run_kinds || []).includes('train');
  const step = trainingStep(run?.steps);
  const series = metrics.data?.metrics?.[step?.node_id] || {};
  const detailStep = (d?.steps || []).find((s) => s.node_id === step?.node_id) || d?.steps?.[0];
  const previous = (runs.data || []).find((r) => r.run_number === d?.previous_number);
  const score = runScore(series);
  const scoreValue = score && last(series[score.key]);
  const loss = last(series.val_loss);
  const bestLoss = series.val_loss?.length ? Math.min(...series.val_loss.map((p) => p[1])) : null;
  const hint = score && scoreHint(score, scoreValue, previous);
  const started = d?.started_at ? utcDate(d.started_at).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' }) : null;
  const control = (action) => {
    setBusy(true);
    apiService.controlExecution(chosenId, action).finally(() => { setBusy(false); runs.reload(); });
  };

  // Repeat the run with the recipe revision it used; the new run is chosen once it starts.
  const rerunSameRecipe = async () => {
    setBusy(true);
    setActionError(null);
    try {
      const started = await rerun(run.execution_id, RERUN_SAME_RECIPE);
      if (started?.execution_id) {
        setParams((p) => { const n = new URLSearchParams(p); n.set('run', started.execution_id); return n; }, { replace: true });
      }
    } catch (e) {
      setActionError(e.message || 'The run could not be started again');
    } finally {
      setBusy(false);
      runs.reload();
    }
  };

  const remove = async () => {
    const ok = await confirm({
      title: `Delete run #${run.run_number ?? ''} · ${run.pipeline_name}?`,
      message: 'Its steps, logs, metrics and lineage are deleted, with the files only this run made. Models registered from it are kept.',
      confirmLabel: 'Delete Run',
      destructive: true,
    });
    if (!ok) return;
    setBusy(true);
    setActionError(null);
    try {
      await deleteRun(run.execution_id);
      setParams((p) => { const n = new URLSearchParams(p); n.delete('run'); return n; }, { replace: true });
    } catch (e) {
      setActionError(e.message || 'The run could not be deleted');
    } finally {
      setBusy(false);
      runs.reload();
    }
  };

  if (runs.data && runs.data.length === 0) {
    return (
      <ProjectEmptyScreen
        area="runs"
        title="Runs"
        art={<EmptyRunsArt />}
        toolbar={(
          <>
            <SegmentedControl variant="pill" ariaLabel="Filter" value={filter} onChange={setFilter} options={EMPTY_FILTERS} />
            <Button variant="outlined" disabled sx={{ '&.Mui-disabled': { color: 'home.faint', borderColor: 'line.control' } }}>Compare</Button>
          </>
        )}
      />
    );
  }

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '18px', lineHeight: 'normal' }}>
      <MasterList
        title="Runs"
        subtitle={(
          <Select
            variant="standard"
            disableUnderline
            value={kinds.some((o) => o.id === kind) ? kind : 'all'}
            onChange={(e) => setKind(e.target.value)}
            inputProps={{ 'aria-label': 'Kind of run' }}
            sx={{ fontSize: 12, color: 'text.secondary', '& .MuiSelect-select': { py: 0 } }}
          >
            {kinds.map((o) => <MenuItem key={o.id} value={o.id} sx={{ fontSize: 12 }}>{o.label}</MenuItem>)}
          </Select>
        )}
        width={270}
        actions={<SegmentedControl variant="pill" ariaLabel="Filter" value={filter} onChange={setFilter} options={FILTERS} small sx={filterSx} />}
        items={shown.map((r) => {
          const line = runLine(r, now);
          return {
            id: r.execution_id,
            primary: `${r.run_number != null ? `#${r.run_number} ` : ''}${r.pipeline_name}`,
            secondary: <Box component="span" role="status" sx={{ color: line.color }}>{line.text}</Box>,
          };
        })}
        selectedId={chosenId}
        onSelect={(id) => setParams((p) => { const n = new URLSearchParams(p); n.set('run', id); n.delete('step'); return n; }, { replace: true })}
        loading={runs.loading && !runs.data}
        more={moreRuns}
        empty="No runs yet. Build a pipeline and press Run."
        footer={<Button variant="outlined" component={RouterLink} to="/compare" fullWidth sx={{ fontSize: 12 }}>Compare selected runs…</Button>}
        footerSx={{ borderTop: 0, p: 0, m: 'auto 12px 14px' }}
      />
      {run && (
        <PageHeading
          title={`Run #${run.run_number ?? d?.number ?? ''} · ${run.pipeline_name}`}
          subtitle={d ? [
            started && `Started ${started}${d.started_by ? ` by ${d.started_by.user_id === me.data?.user_id ? 'you' : d.started_by.name}` : ''}`,
            d.seed != null && `seed ${d.seed}`,
            d.code_commit && `commit ${d.code_commit}`,
          ].filter(Boolean).join(' · ') : null}
        >
          {ACTIVE.has(run.status) && (
            <>
              <Can action="write" what="control a run"><Button variant="outlined" disabled={busy} onClick={() => control(run.status === 'paused' ? 'resume' : 'pause')}>
                {run.status === 'paused' ? 'Resume' : 'Pause'}
              </Button></Can>
              <Can action="write" what="stop a run"><Button variant="outlined" disabled={busy} sx={{ color: 'error.main' }} onClick={() => control('stop')}>Stop</Button></Can>
            </>
          )}
          {run.status === 'failed' && (
            <Button variant="outlined" component={RouterLink} to={`/runs/${encodeURIComponent(run.execution_id)}/failure`}>Why It Failed</Button>
          )}
          <Button variant="outlined" component={RouterLink} to={runLogsPath(run.execution_id)}>
            {ACTIVE.has(run.status) ? 'Live logs' : 'Logs'}
          </Button>
          <DiscussionButton target={{ kind: 'run', id: run.execution_id }} label={`Run #${run.run_number ?? ''} · ${run.pipeline_name}`} />
          <Button variant="outlined" onClick={() => onOpenInBuilder?.(run)}>Open in Canvas</Button>
          {!ACTIVE.has(run.status) && (
            <Can action="write" what="delete a run"><ActionButton icon={DeleteOutlineOutlined} label="Delete" color="error" disabled={busy} onClick={remove}/></Can>
          )}
        </PageHeading>
      )}
      {run && <LineageStrip executionId={run.execution_id} version={run.status} />}
      {run && d?.recipe_binding && (
        <RunRecipe binding={d.recipe_binding} canRerun={!ACTIVE.has(run.status)} busy={busy} onRerun={rerunSameRecipe} />
      )}
      {((runs.loading && !runs.data) || (detail.loading && !detail.data)) && <LinearProgress />}
      {runs.error && <Alert severity="error">{runs.error}</Alert>}
      {actionError && <Alert severity="error" onClose={() => setActionError(null)}>{actionError}</Alert>}
      {confirmDialog}
      {run && (
        <>
          {trains ? (
          <>
          <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: '10px' }}>
            {score && (
              <StatTile sx={{ ...designTileSx, flex: '1 1 120px' }} label={score.label} value={fixed3(scoreValue)}
                        hint={hint?.text || ' '} hintColor={hint?.good === false ? 'error.main' : 'success.main'} />
            )}
            <StatTile sx={{ ...designTileSx, flex: '1 1 120px' }} label="Validation loss" value={fixed3(loss)}
                      hint={loss !== null && loss === bestLoss ? 'best so far' : ' '} />
            <StatTile sx={{ ...designTileSx, flex: '1 1 120px' }} label="Epoch"
                      value={detailStep?.epoch != null ? `${detailStep.epoch} / ${detailStep.epochs_total}` : '—'}
                      hint={detailStep?.eta_seconds ? `about ${Math.max(1, Math.round(detailStep.eta_seconds / 60))} min left` : ' '} />
            <StatTile sx={{ ...designTileSx, flex: '1 1 120px' }} label="Memory"
                      value={detailStep?.memory_used_gb != null ? `${detailStep.memory_used_gb} GB` : '—'}
                      hint={detailStep?.memory_reserved_gb != null ? `of ${detailStep.memory_reserved_gb} GB reserved` : ' '} />
          </Box>
          <RunChart series={series} epochs={detailStep?.epochs_total} epoch={detailStep?.epoch} />
          </>
          ) : <RunSummaryTiles run={run} now={now} />}
          <RunPictures key={chosenId} pictures={pictures.data?.pictures} />
          <RunViews key={`views-${chosenId}`} data={views.data} />
          <StepTable now={now} steps={run.steps || []} highlight={linkedStep} etaSeconds={run.status === 'running' ? detailStep?.eta_seconds : null} />
        </>
      )}
    </Box>
  );
}
