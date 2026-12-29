// Recent pipeline runs from GET /pipelines/executions: polled every 2 s while a run is live, every 15 s otherwise, and
// not while the tab is hidden. The Dashboard also refetches on a socket execution update while no run is live.
import { useCallback, useState } from 'react';
import { apiService } from '../services/api';
import usePolling from './usePolling';

const LIVE_POLL_MS = 2000;
const IDLE_POLL_MS = 15000;
export const LIVE_RUN_STATES = new Set(['created', 'pending', 'validating', 'running', 'paused']);

export const usePipelineRuns = () => {
  const [runs, setRuns] = useState([]);
  const [error, setError] = useState(null);

  const refresh = useCallback(async () => {
    try {
      const data = await apiService.listExecutions(30);
      setRuns(Array.isArray(data?.executions) ? data.executions : []);
      setError(null);
    } catch (err) {
      setError(err?.message || err?.detail || 'Backend unreachable');
    }
  }, []);

  const liveCount = runs.filter((r) => LIVE_RUN_STATES.has(r.status)).length;
  usePolling(refresh, { busy: liveCount > 0, fastMs: LIVE_POLL_MS, idleMs: IDLE_POLL_MS });
  return { runs, error, refresh, liveCount };
};
