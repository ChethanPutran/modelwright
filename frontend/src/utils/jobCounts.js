// How many of a list of runs or jobs are unfinished, completed and failed, for the Active Jobs tab.
const LIVE = new Set(['created', 'pending', 'validating', 'queued', 'running', 'paused']);

export const statusCounts = (items) => ({
  running: (items || []).filter((i) => LIVE.has(i.status)).length,
  completed: (items || []).filter((i) => i.status === 'completed').length,
  failed: (items || []).filter((i) => i.status === 'failed').length,
});
