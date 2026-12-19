// One mapping from a job, step or run status to its tone and label, used by every status indicator (StatusDot).
// Tones match the theme palette: success, info, warning, error, or neutral (grey).

const TONES = {
  completed: 'success',
  succeeded: 'success',
  success: 'success',
  healthy: 'success',
  running: 'info',
  started: 'info',
  queued: 'neutral',
  pending: 'neutral',
  created: 'neutral',
  skipped: 'neutral',
  paused: 'warning',
  cancelled: 'warning',
  canceled: 'warning',
  stopped: 'warning',
  interrupted: 'warning',
  failed: 'error',
  error: 'error',
  unhealthy: 'error',
};

/** Theme colour of each tone, for dots and bars. */
export const TONE_COLOR = {
  success: 'success.main', info: 'info.main', warning: 'warning.main', error: 'error.main', neutral: 'text.disabled',
};

/** The tone of a status: success, info, warning, error or neutral. */
export const statusTone = (status) => TONES[String(status || '').toLowerCase()] || 'neutral';

/** A status as a label: "running" -> "Running"; empty -> "Pending". */
export function statusLabel(status) {
  const text = String(status || 'pending').replace(/_/g, ' ');
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** The status to show for a job: a running job that is paused shows as paused. */
export const jobDisplayStatus = (job) => (job?.control === 'paused' && job?.status === 'running' ? 'paused' : job?.status);

// A background job (Hub import, labeling) that is held reports status 'paused'; a pipeline step keeps 'running' with
// control 'paused'. Both can be resumed or stopped.
const CONTROLLABLE = new Set(['running', 'pending', 'queued', 'paused']);

/** Whether a job is held (Resume instead of Pause). */
export const isJobPaused = (job) => job?.status === 'paused' || job?.control === 'paused';

/** Whether a job can still be paused, resumed or stopped. */
export const isJobControllable = (job) => CONTROLLABLE.has(job?.status);
