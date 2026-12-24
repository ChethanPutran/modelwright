import { useState, useCallback, useEffect, useRef } from 'react';
import { apiService } from '../services/api';
import usePolling from './usePolling';

const ACTIVE = new Set(['pending', 'queued', 'running', 'paused']);
const LIVE_POLL_MS = 3000;
const IDLE_POLL_MS = 15000;
const SOCKET_REFRESH_MS = 400;

// Jobs come from GET /jobs (every job the orchestrator knows about), polled
// every 3 s while a job is unfinished, every 15 s otherwise, and not while the tab is hidden: Active Jobs shows the
// unfinished ones, History the rest.
export const useJobs = () => {
  const [jobs, setJobs] = useState([]);
  const [selectedJob, setSelectedJob] = useState(null);
  const [jobMetrics, setJobMetrics] = useState(null);

  const refresh = useCallback(async () => {
    try {
      const data = await apiService.listAllJobs(100);
      setJobs(data?.jobs || []);
    } catch {
      // Backend unreachable: keep the last list.
    }
  }, []);

  const activeCount = jobs.filter((j) => ACTIVE.has(j.status)).length;
  usePolling(refresh, { busy: activeCount > 0, fastMs: LIVE_POLL_MS, idleMs: IDLE_POLL_MS });

  // A job update over the WebSocket means something changed: refetch, once for a burst of updates.
  const socketTimer = useRef(null);
  useEffect(() => () => clearTimeout(socketTimer.current), []);
  const updateFromSocket = useCallback(() => {
    clearTimeout(socketTimer.current);
    socketTimer.current = setTimeout(refresh, SOCKET_REFRESH_MS);
  }, [refresh]);

  const cancelJob = useCallback(
    async (jobId) => {
      const job = jobs.find((j) => j.id === jobId);
      if (job?.type === 'data_collection') await apiService.cancelDataCollectionJob(jobId);
      else await apiService.cancelTrainingJob(jobId);
      refresh();
    },
    [jobs, refresh]
  );

  const activeJobs = jobs.filter((j) => ACTIVE.has(j.status));
  const jobHistory = jobs.filter((j) => !ACTIVE.has(j.status));

  return {
    activeJobs,
    jobHistory,
    allJobs: jobs,
    selectedJob,
    setSelectedJob,
    jobMetrics,
    setJobMetrics,
    updateFromSocket,
    cancelJob,
    refresh,
  };
};
