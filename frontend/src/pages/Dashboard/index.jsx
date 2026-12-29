// src/pages/Dashboard/index.jsx
import React, { useState, useEffect, useCallback } from 'react';
import {
  Container, Box, Chip, Snackbar, Alert, Zoom,
} from '@mui/material';
import {
  TravelExplore as TravelExploreIcon,
} from '@mui/icons-material';

import { DataCollectionMonitor } from './components/DataCollectionMonitor';

import { TabPanel } from './components/TabPanel';
import { BuilderTab } from './components/BuilderTab';
import { HistoryTab } from './components/HistoryTab';
import { ActiveJobsTab } from './components/ActiveJobsTab';
import LogsView from '../Runs/LogViewer/LogsView';
import RunsView from '../Runs/RunsView';
import { ArtifactsTab } from './components/ArtifactsTab';
import { NODE_TO_STAGE } from '../../constants/nodeTypes';
import { SectionBoundary } from '../../components/SectionBoundary';
import { SavePipelineDialog } from './components/SavePipelineDialog';
import { JobDetailsDialog } from './components/JobDetailsDialog';
import { rehydrateJobs } from '../../utils/rehydrateJobs';
import { getPipelineEdges } from '../../utils/pipelineEdges';
import { documentFromStages } from './components/builder/canvasModel';
import { createDefinition, getDefinition, saveDefinition } from './components/builder/api';
import { copiedFrom, saveCanvas } from './components/builder/savedCanvas';
import { wireSavedEdges } from './components/builder/connect';

import { useWebSocketContext } from '../../context/useWebSocketContext';
import { useStatistics } from '../../hooks/useStatistics';
import { usePipelineHistory } from '../../hooks/usePipelineHistory';
import { useJobs } from '../../hooks/useJobs';
import { usePipelineExecution } from '../../hooks/usePipelineExecution';
import { useCollectionProgress } from '../../hooks/useCollectionProgress';
import { usePersistentState } from '../../hooks/usePersistentState';
import { usePipelineRuns } from '../../hooks/usePipelineRuns';
import { apiService } from '../../services/api';
import { errorText } from '../../utils/plannedAction';
import { STAGE_DEFINITIONS } from '../../constants/pipelineStages';
import { DASHBOARD_TABS, tabFromSearch, withTab } from '../../navigation/sections';
import { StatusDot, ToolbarActions } from '../../components/ui';
import { useNavigate, useParams, useSearchParams } from 'react-router-dom';


const isPlainObject = (v) => v != null && typeof v === 'object' && !Array.isArray(v);
const isStageList = (v) =>
  Array.isArray(v) && v.every((s) => isPlainObject(s) && typeof s.id === 'string' && typeof s.type === 'string');

const Dashboard = () => {
  // Single source of truth for connection state — comes from WebSocketProvider
  const { isConnected: wsConnected, subscribe } = useWebSocketContext();

  // Builder state survives a page refresh.
  // The tab is in the URL (?tab=runs) so each sidebar row opens its own tab; the last tab shown is remembered for a
  // bare /dashboard.
  const [storedTab, setStoredTab] = usePersistentState(
    'dashboard.tab', 0, (v) => Number.isInteger(v) && v >= 0 && v < DASHBOARD_TABS.length
  );
  const [searchParams, setSearchParams] = useSearchParams();
  // /pipelines/:pipelineId shows that saved pipeline on the canvas (the builder tab); other tabs live under /dashboard.
  const { pipelineId: routePipelineId } = useParams();
  const navigate = useNavigate();
  const urlTab = routePipelineId ? 0 : tabFromSearch(searchParams);
  const currentTab = urlTab >= 0 ? urlTab : storedTab;
  const setCurrentTab = useCallback((index) => {
    setStoredTab(index);
    if (routePipelineId) navigate({ pathname: '/dashboard', search: `?${withTab('', index)}` });
    else setSearchParams((prev) => withTab(prev, index), { replace: true });
  }, [setStoredTab, setSearchParams, routePipelineId, navigate]);
  useEffect(() => {
    if (urlTab < 0) {
      setSearchParams((prev) => withTab(prev, storedTab), { replace: true });
    }
  }, [urlTab, storedTab, setSearchParams]);
  const [pipeline, setPipeline] = usePersistentState('builder.pipeline', [], isStageList);
  // Builder stages of each run, to reopen a run in the builder.
  const [runStages, setRunStages] = usePersistentState('runs.stages', {}, isPlainObject);
  // The saved pipeline the canvas was last kept as (builder/savedCanvas.js).
  const [savedLink, setSavedLink] = usePersistentState('builder.saved', null, (v) => v === null || isPlainObject(v));
  const runs = usePipelineRuns();
  const [saveDialogOpen, setSaveDialogOpen] = useState(false);
  const [jobDetailsDialog, setJobDetailsDialog] = useState(false);
  const autoRefresh = true;
  const [snackbar, setSnackbar] = useState({
    open: false,
    message: '',
    severity: 'info',
  });

  const notify = useCallback(
    (message, severity = 'info') => setSnackbar({ open: true, message, severity }),
    []
  );
  const closeSnackbar = useCallback(
    () => setSnackbar((s) => ({ ...s, open: false })),
    []
  );

  const { statistics } = useStatistics(autoRefresh);
  const { pipelineHistory, saveToHistory, deleteFromHistory } = usePipelineHistory();
  const jobs = useJobs();

  // usePipelineExecution now pulls subscribeToExecution from the context itself,
  // so Dashboard just passes pipeline + setter.
  const execution = usePipelineExecution(pipeline, setPipeline);

  // Live per-scraper status of data collection stages.
  const collection = useCollectionProgress([
    ...pipeline.filter((s) => s.type === 'data_collection').map((s) => s.jobId),
    ...runs.runs.flatMap((r) => (r.steps || []).filter((st) => st.type === 'data_ingestion').map((st) => st.job_id)),
  ]);
  const [hiddenCollectionJob, setHiddenCollectionJob] = useState(null);
  const collectionRunKey = collection.latest
    ? `${collection.latest.jobId}:${collection.latest.snapshot.started_at}`
    : null;
  const collectionSnapshot =
    collection.latest && collectionRunKey !== hiddenCollectionJob
      ? collection.latest.snapshot
      : null;

  // -------------------- WebSocket event subscriptions --------------------
  // The provider already handles connect/disconnect. We only register listeners.
  useEffect(() => {
    const offExec = subscribe('execution_update', (data) => {
      console.log('Execution update received:', data);
      execution.updatePipelineStatus(data);
      // No run is polled for while none is live, so a run that starts elsewhere (CLI, an automation) shows up here.
      if (!runs.liveCount) runs.refresh();
    });

    const offJob = subscribe('job_update', (data) => {
      console.log('Job update received:', data);
      jobs.updateFromSocket(data);
    });

    return () => {
      offExec();
      offJob();
      // No wsService.disconnect() here — the provider owns the socket lifecycle.
    };
  }, [subscribe, execution.updatePipelineStatus, jobs.updateFromSocket, runs.liveCount, runs.refresh]);

  // -------------------- Handlers --------------------
  // Keep the canvas as a saved pipeline of the project; resolves to it.
  const keepCanvas = useCallback(async (name = null) => {
    const document = documentFromStages(pipeline, getPipelineEdges(pipeline));
    const link = await saveCanvas({ stages: pipeline, document, link: savedLink, name, api: { createDefinition, getDefinition, saveDefinition } });
    const kept = new Set(pipeline.map((s) => s.id));
    setSavedLink(link);
    setPipeline((prev) => prev.map((s) => (kept.has(s.id) ? { ...s, savedAs: link.id } : s)));
    return link;
  }, [pipeline, savedLink, setSavedLink, setPipeline]);

  const handleRun = useCallback(async () => {
    let pipelineId = copiedFrom(pipeline);
    let unsaved = null; // why the pipeline could not be saved: it runs all the same
    if (pipeline.length && !pipelineId) {
      try {
        pipelineId = (await keepCanvas()).id;
      } catch (err) {
        unsaved = errorText(err);
      }
    }
    const result = await execution.run(pipelineId);
    if (result.ok) {
      if (unsaved) notify(`Pipeline started, but it was not saved to the project's pipelines: ${unsaved}`, 'warning');
      else notify('Pipeline started. It is under Pipeline Canvas.', 'success');
      if (result.executionId) {
        setRunStages((prev) => {
          // keep the 30 most recent runs
          const entries = Object.entries({ ...prev, [result.executionId]: pipeline }).slice(-30);
          return Object.fromEntries(entries);
        });
      }
      runs.refresh();
      // Open the run's log, which says what each step is doing, including that it is waiting for a compute unit.
      if (result.executionId) navigate(`/dashboard?tab=logs&run=${encodeURIComponent(result.executionId)}`);
      else setCurrentTab(1);
    }
    else if (result.reason === 'empty')
      notify('Please add stages to the pipeline first', 'warning');
    else notify(`Pipeline execution failed: ${result.reason || 'no reason given'}`, 'error');
    return result;
  }, [execution, keepCanvas, notify, pipeline, runs, setRunStages, setCurrentTab, navigate]);

  // Saved twice: in this browser's history, and as a saved pipeline of the project (POST /pipelines/definitions).
  const handleSave = useCallback(
    async (name) => {
      saveToHistory(pipeline, name);
      try {
        const saved = await keepCanvas(name);
        notify(`Saved "${saved.name}" to the project's pipelines`, 'success');
      } catch (err) {
        notify(`Saved to history only; the project's copy failed: ${errorText(err)}`, 'warning');
      }
    },
    [pipeline, keepCanvas, saveToHistory, notify]
  );

  const handleViewJobDetails = useCallback(
    (job) => {
      jobs.setSelectedJob(job);
      setJobDetailsDialog(true);
    },
    [jobs]
  );

  const handleCancelJob = useCallback(
    async (id) => {
      try {
        await jobs.cancelJob(id);
        notify('Job cancelled successfully', 'success');
      } catch (err) {
        console.error(err);
        notify('Failed to cancel job', 'error');
      }
    },
    [jobs, notify]
  );

  const handleLoadFromHistory = useCallback(
  async (item) => {
    notify(`Re-registering jobs for "${item.name}"…`, 'info');
    try {
      const rehydrated = await rehydrateJobs(item.stages);
      setPipeline(rehydrated);
      setCurrentTab(0);

      const failed = rehydrated.filter((s) => !s.jobId).length;
      if (failed > 0) {
        notify(
          `Loaded "${item.name}" — ${failed} stage${
            failed > 1 ? 's' : ''
          } failed to register`,
          'warning'
        );
      } else {
        notify(`Loaded "${item.name}"`, 'success');
      }
    } catch (err) {
      console.error(err);
      notify(`Failed to load "${item.name}"`, 'error');
    }
  },
  [setPipeline, notify, setCurrentTab]
);

  const handleScraperControl = useCallback(
    async (jobIdOrNull, scraperId, action) => {
      const jobId = jobIdOrNull || collection.latest?.jobId;
      if (!jobId) return;
      try {
        if (scraperId) await apiService.controlScraper(jobId, scraperId, action);
        else await apiService.controlJob(jobId, action);
        notify(`${scraperId || 'Data collection'}: ${action} requested`, action === 'resume' ? 'success' : 'warning');
      } catch (err) {
        notify(err?.detail || err?.message || `Could not ${action}`, 'error');
      }
    },
    [collection.latest, notify]
  );

  const handleJobControl = useCallback(
    async (jobId, action) => {
      try {
        const res = await apiService.controlJob(jobId, action);
        notify(res?.note || `${action} requested`, action === 'resume' ? 'success' : 'warning');
        jobs.refresh();
      } catch (err) {
        notify(err?.detail || err?.message || `Could not ${action}`, 'error');
      }
    },
    [jobs, notify]
  );

  // Load a run's steps back into the builder (to change settings and re-run).
  const handleOpenRunInBuilder = useCallback(
    async (run) => {
      const saved = runStages[run.execution_id];
      const stages = Array.isArray(saved) && saved.length
        ? saved
        : (run.steps || []).map((step) => {
            // A plugin's stage runs as the plugin_stage node; its job config names the stage (D27 §5).
            const plugin = step.type === 'plugin_stage' && step.settings?.stage;
            const type = plugin ? step.settings.stage : NODE_TO_STAGE[step.type] || step.type;
            const def = STAGE_DEFINITIONS.find((d) => d.id === type);
            return {
              id: step.node_id,
              type,
              name: step.name || def?.name || type,
              description: `${def?.name || type} stage`,
              config: (plugin ? step.settings.settings : step.settings) || {},
              color: def?.color,
            };
          });
      notify('Opening run in the builder…', 'info');
      try {
        const rehydrated = await rehydrateJobs(stages.map((s) => ({ ...s, status: 'pending', progress: 0 })));
        setPipeline(rehydrated);
        setCurrentTab(0);
        notify('Loaded into the builder: change settings and run again', 'success');
      } catch (err) {
        notify(`Could not open run: ${err.message}`, 'error');
      }
    },
    [runStages, notify, setPipeline, setCurrentTab]
  );

  // Run a saved pipeline: copy its steps into the builder (registering their jobs) and leave the saved view.
  const handleCopyDefinition = useCallback(
    async (definition) => {
      const known = (definition?.document?.nodes || []).filter((n) => STAGE_DEFINITIONS.some((d) => d.id === n.type));
      const stages = known.map((n) => {
        const def = STAGE_DEFINITIONS.find((d) => d.id === n.type);
        return { id: n.id, type: n.type, name: n.name, description: `${def.name} stage`, config: n.settings || {}, color: def.color, position: n.position, summary: n.summary, status: 'pending', progress: 0, definitionId: definition.id };
      });
      // The saved arrows become the inputs of the steps they point to, which is how the builder keeps an arrow.
      const wired = wireSavedEdges(stages, definition?.document?.edges, STAGE_DEFINITIONS);
      notify(`Copying "${definition.name}" into the builder…`, 'info');
      const rehydrated = await rehydrateJobs(wired.stages);
      setPipeline(rehydrated);
      if (routePipelineId) {
        navigate('/dashboard?tab=builder', { replace: true });
      } else {
        setSearchParams((prev) => {
          const next = new URLSearchParams(prev);
          next.delete('pipeline');
          return next;
        }, { replace: true });
      }
      const skipped = (definition?.document?.nodes || []).length - known.length;
      const arrows = wired.skipped.length;
      notify(`Copied into the builder${skipped ? ` (${skipped} step${skipped > 1 ? 's' : ''} without a builder stage left out)` : ''}${arrows ? ` (${arrows} arrow${arrows > 1 ? 's' : ''} could not be kept: their step already has that input set)` : ''}: press Run to start it`, arrows ? 'warning' : 'success');
    },
    [notify, setPipeline, setSearchParams, routePipelineId, navigate]
  );

  // After a refresh (or backend restart) make sure every stage's job still
  // exists on the backend; re-create the ones that don't and sync statuses.
  const reconciled = React.useRef(false);
  useEffect(() => {
    if (reconciled.current || pipeline.length === 0) return;
    reconciled.current = true;
    (async () => {
      let known;
      try {
        known = new Map(((await apiService.listAllJobs(500))?.jobs || []).map((j) => [String(j.id), j]));
      } catch {
        return; // backend down: keep what we have
      }
      const missing = pipeline.filter((s) => !s.jobId || !known.has(String(s.jobId)));
      const fresh = missing.length ? await rehydrateJobs(missing) : [];
      const freshById = new Map(fresh.map((s) => [s.id, s]));
      setPipeline((prev) =>
        prev.map((s) => {
          if (freshById.has(s.id)) return freshById.get(s.id);
          const job = known.get(String(s.jobId));
          return job ? { ...s, status: job.status, progress: job.progress ?? s.progress, error: job.error || null } : s;
        })
      );
      if (missing.length) notify(`Re-registered ${missing.length} stage job(s) with the backend`, 'info');
    })();
  }, [pipeline, setPipeline, notify]);

  // -------------------- Render --------------------
  return (
    <Container maxWidth="xl" disableGutters sx={{ position: 'relative' }}>
      {/* The builder, artifacts, runs and logs designs have no live-updates indicator in the toolbar. */}
      {!['builder', 'artifacts', 'runs', 'logs'].includes(DASHBOARD_TABS[currentTab]) && (
        <ToolbarActions>
          <StatusDot status={wsConnected ? 'healthy' : 'failed'} label={wsConnected ? 'Live updates on' : 'Live updates off'} />
        </ToolbarActions>
      )}

      <TabPanel value={currentTab} index={0}>
        <SectionBoundary name="Pipeline builder" onReset={() => setPipeline([])} resetLabel="Clear pipeline">
        <BuilderTab
          pipeline={pipeline}
          setPipeline={setPipeline}
          onRun={handleRun}
          onSave={() => setSaveDialogOpen(true)}
          isRunning={execution.isRunning}
          notify={notify}
          runStage={execution.runStage}
          executionId={execution.executionId}
          executionLogs={execution.executionLogs}
          definitionId={routePipelineId || searchParams.get('pipeline')}
          pathRoute={Boolean(routePipelineId)}
          onCloseDefinition={handleCopyDefinition}
          onOpenRuns={() => setCurrentTab(1)}
        />
        </SectionBoundary>
      </TabPanel>

      <TabPanel value={currentTab} index={1}>
        <SectionBoundary name="Pipeline runs">
          <RunsView onOpenInBuilder={handleOpenRunInBuilder} />
        </SectionBoundary>
      </TabPanel>

      <TabPanel value={currentTab} index={2}>
        <SectionBoundary name="History">
        <HistoryTab
          pipelineHistory={pipelineHistory}
          onLoad={handleLoadFromHistory}
          onDelete={deleteFromHistory}
          onViewDetails={(item) => {
            setPipeline(item.stages);
            setCurrentTab(0);
          }}
          jobHistory={jobs.jobHistory}
          onViewJobDetails={handleViewJobDetails}
        />
        </SectionBoundary>
      </TabPanel>

      <TabPanel value={currentTab} index={3}>
        <SectionBoundary name="Active jobs">
        <ActiveJobsTab
          activeJobs={jobs.activeJobs}
          statistics={statistics}
          onCancel={handleCancelJob}
          onViewDetails={handleViewJobDetails}
          onControl={handleJobControl}
        />
        </SectionBoundary>
      </TabPanel>

      <TabPanel value={currentTab} index={4}>
        <SectionBoundary name="Execution logs">
          <LogsView executionId={execution.executionId} />
        </SectionBoundary>
      </TabPanel>

      <TabPanel value={currentTab} index={5}>
        <SectionBoundary name="Artifacts">
          <ArtifactsTab />
        </SectionBoundary>
      </TabPanel>

      {/* Dialogs */}
      <SavePipelineDialog
        open={saveDialogOpen}
        onClose={() => setSaveDialogOpen(false)}
        onSave={handleSave}
        stageCount={pipeline.length}
      />
      <JobDetailsDialog
        open={jobDetailsDialog}
        onClose={() => setJobDetailsDialog(false)}
        job={jobs.selectedJob}
        metrics={jobs.jobMetrics}
      />

      {/* Snackbar */}
      <Snackbar
        open={snackbar.open}
        autoHideDuration={4000}
        onClose={closeSnackbar}
        anchorOrigin={{ vertical: 'bottom', horizontal: 'right' }}
      >
        <Alert severity={snackbar.severity} onClose={closeSnackbar} variant="filled">
          {snackbar.message}
        </Alert>
      </Snackbar>

      {/* Reopen the data collection monitor after it was closed */}
      {currentTab !== 1 && collection.latest && !collectionSnapshot && (
        <Chip
          icon={<TravelExploreIcon />}
          label={`Data collection: ${collection.latest.snapshot.total_collected}/${collection.latest.snapshot.limit}`}
          color={collection.latest.snapshot.state === 'running' ? 'info' : 'default'}
          onClick={() => setHiddenCollectionJob(null)}
          sx={{ position: 'fixed', bottom: 32, right: 96, zIndex: 1000, boxShadow: 3 }}
        />
      )}

      {/* Live monitors: data collection + execution */}
      {/* The runs tab shows these inline, so the floating panel stays out of the way there. */}
      {currentTab !== 1 && collectionSnapshot && (
        <Zoom in>
          <Box
            sx={{
              position: 'fixed',
              bottom: 80,
              right: 24,
              width: { xs: 'calc(100vw - 48px)', sm: 520 },
              // Stay below the 64px app bar: 80px bottom offset + 16px gap.
              maxHeight: 'calc(100vh - 160px)',
              overflowY: 'auto',
              zIndex: 1000,
              display: 'flex',
              flexDirection: 'column',
              gap: 1.5,
              // Keep cards at full height so the panel scrolls; otherwise
              // flex shrinks them and their content is clipped.
              '& > *': { flexShrink: 0 },
              overscrollBehavior: 'contain',
            }}
          >
            <SectionBoundary name="Live monitor">
              {collectionSnapshot && (
                <DataCollectionMonitor
                  snapshot={collectionSnapshot}
                  onClose={() => setHiddenCollectionJob(collectionRunKey)}
                  onControl={(scraperId, action) => handleScraperControl(null, scraperId, action)}
                />
              )}
            </SectionBoundary>
          </Box>
        </Zoom>
      )}
    </Container>
  );
};

export default Dashboard;