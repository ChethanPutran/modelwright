// The machine page's wording and links (D28), from GET /compute/machines/{id} and its steps. Pure functions, so they
// can be tested without React.

import { machinePath } from '../../navigation/objectRoutes.js';

const enc = encodeURIComponent;

export { machinePath };

/** The machine part of a compute unit id ('lab-2/gpu0' → 'lab-2'); a bare machine id is returned as it is. */
export const machineOfUnit = (unitId) => (unitId ? String(unitId).split('/')[0] : null);

const gb = (v) => `${Number(v).toLocaleString(undefined, { maximumFractionDigits: 1 })} GB`;

/** "4× A100 80GB 80 GB · 64 CPU · 512 GB", or "CPU only · 8 CPU · 16 GB". */
export function hardwareText(hw) {
  const groups = {};
  (hw?.gpus || []).forEach((g) => {
    // Many GPU names already carry their memory ("A100 80GB").
    const key = /\d\s*GB/i.test(g.name) ? g.name : `${g.name} ${gb(g.memory_gb)}`;
    groups[key] = (groups[key] || 0) + 1;
  });
  const parts = Object.entries(groups).map(([name, n]) => `${n}× ${name}`);
  if (!parts.length) parts.push('CPU only');
  if (hw?.cpu_count) parts.push(`${hw.cpu_count} CPU`);
  if (hw?.memory_gb) parts.push(gb(hw.memory_gb));
  return parts.join(' · ');
}

// Presentation only: the tone and wording of a machine's state.
export const MACHINE_TONE = { online: 'healthy', lost: 'failed', draining: 'paused', waiting_for_agent: 'queued', agent_lost: 'failed' };
export const MACHINE_LABEL = { online: 'Online', lost: 'Lost', draining: 'Draining', waiting_for_agent: 'Waiting for its agent', agent_lost: 'Agent lost' };

// Presentation only: the tone and wording of a worker's state (the agent's, else its heartbeat's).
export const UNIT_TONE = {
  running: 'running', draining: 'paused', backoff: 'paused', crash_loop: 'failed', failed: 'failed', stopped: 'stopped',
  unknown: 'queued', healthy: 'running', stale: 'failed',
};
export const UNIT_LABEL = {
  running: 'Running', draining: 'Finishing its step', backoff: 'Restarting', crash_loop: 'Crash loop', failed: 'Cannot start',
  stopped: 'Stopped', unknown: 'Not reported', healthy: 'Running', stale: 'Stopped reporting',
};

/** "rank 2 of 4" for a step that spans several machines' units (gang), the first of its units on this machine. */
export function rankText(entry, machineId) {
  const units = entry.placed_units || [];
  if (units.length < 2) return null;
  const rank = units.findIndex((u) => machineOfUnit(u) === machineId);
  return rank < 0 ? null : `rank ${rank + 1} of ${units.length}`;
}

/** Where a step opens: a failed one at its failure page, any other at its run with the step marked. */
export const stepPath = (step) => (step.status === 'failed'
  ? `/runs/${enc(step.execution_id)}/failure`
  : `/dashboard?tab=runs&run=${enc(step.execution_id)}&step=${enc(step.node_id)}`);

const STATUS_WORD = { completed: 'succeeded', failed: 'failed', cancelled: 'cancelled' };

/** "62 succeeded · 3 failed" (statuses with no steps are left out); '' when nothing ended. */
export function countsText(counts) {
  return Object.entries(STATUS_WORD)
    .filter(([key]) => counts?.[key])
    .map(([key, word]) => `${counts[key]} ${word}`)
    .join(' · ');
}

// The History filters: the status choices and the time windows, in hours.
export const HISTORY_STATUSES = [
  { id: 'all', label: 'All' }, { id: 'failed', label: 'Failed' }, { id: 'completed', label: 'Succeeded' },
];
export const HISTORY_WINDOWS = [{ id: '24', label: '24 h' }, { id: '168', label: '7 d' }, { id: '720', label: '30 d' }];

/** The query of GET /compute/machines/{id}/steps for a status choice and a window (hours), at `now` (ms). */
export function historyQuery(status, hours, cursor = null, now = Date.now()) {
  return {
    status,
    since: new Date(now - Number(hours) * 3600000).toISOString(),
    ...(cursor ? { cursor } : {}),
  };
}

/** The workers a "Drain all" asks to drain: planned units that are not drained already. */
export const drainable = (workers) => (workers || []).filter((w) => w.unit && w.actions.includes('drain'));

/** What a worker uses, e.g. "GPU 0, 1 · gpu" or "cpu"; '—' when it reports neither. */
export function usesText(worker) {
  const parts = [];
  if (worker.gpus?.length) parts.push(`GPU ${worker.gpus.join(', ')}`);
  if (worker.pools?.length) parts.push(worker.pools.join(', '));
  return parts.join(' · ') || '—';
}

/** The detail line under a worker's state: its pid, restarts, last exit code and message. */
export function workerDetail(worker) {
  return [
    worker.pid ? `pid ${worker.pid}` : null,
    worker.restarts ? `${worker.restarts} restart${worker.restarts > 1 ? 's' : ''}` : null,
    worker.last_exit_code !== null && worker.last_exit_code !== undefined ? `last exit ${worker.last_exit_code}` : null,
    worker.message || null,
  ].filter(Boolean).join(' · ');
}

/** Elapsed time since `iso` at `now` (ms), in seconds; null when unknown. */
export function elapsedSeconds(iso, now = Date.now()) {
  if (!iso) return null;
  const t = new Date(iso).getTime();
  return Number.isNaN(t) ? null : Math.max(0, (now - t) / 1000);
}

// The Compute screen's one-line summary of a machine (the rest is on its page): workers, running steps, and when a lost
// machine last reported.
export function machineSummary(m, ago) {
  const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
  const parts = [plural(m.worker_count, 'worker'), `${m.active_steps} running`];
  if (m.status === 'lost') parts.push(`last heard ${ago(m.last_heartbeat_at)}`);
  return parts.join(' · ');
}

// The note under a worker's log: how much of it is shown and who read it when.
export function logNote(tail, size, time) {
  const lines = tail.text ? tail.text.split('\n').length : 0;
  const shown = tail.truncated
    ? `last ${lines} line${lines === 1 ? '' : 's'}${tail.size_bytes ? ` of ${size(tail.size_bytes)}` : ''}`
    : `${lines} line${lines === 1 ? '' : 's'}, the whole log`;
  return `${shown} · read ${time(tail.read_at)} ${tail.source === 'api' ? 'from the API\'s own log' : 'by the machine\'s agent'} · secrets hidden`;
}
