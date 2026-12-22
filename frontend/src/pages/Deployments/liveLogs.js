// The Live logs panel's state (D26 §4): events of GET /deployment/deployments/{id}/logs folded into lines that
// LogLines shows ({ line, timestamp, level, message, node_id }), with the startup log first and then the model
// servers' output. Pure, so it is unit tested.

export const MAX_LINES = 5000;

export const logsPath = (deploymentId, { tail = 200 } = {}) =>
  `/deployment/deployments/${encodeURIComponent(deploymentId)}/logs?tail=${tail}&follow=true`;

// The source column: 'startup' for the deploy step's log, else the replica (container or pod) name.
export const STARTUP = 'startup';

// A container line has no level of its own: read one from the usual markers so errors stand out.
export function guessLevel(text) {
  if (/\b(ERROR|CRITICAL|FATAL)\b|Traceback \(most recent call last\)/.test(text)) return 'error';
  if (/\bWARN(ING)?\b/.test(text)) return 'warning';
  return 'info';
}

export const initialState = () => ({ phase: 'connecting', status: null, lines: [], next: 1, notice: null });

/** The state after one stream event ({ event, data }); a heartbeat never reaches here. */
export function reduce(state, event, data) {
  if (event === 'phase') return { ...state, phase: data.phase, status: data.status ?? state.status };
  if (event === 'notice') return { ...state, notice: data.text };
  if (event !== 'line') return state;
  const startup = data.source === STARTUP;
  const entry = {
    line: state.next,
    timestamp: data.at,
    level: data.level || (startup ? 'info' : guessLevel(data.text || '')),
    message: data.text || '',
    node_id: startup ? STARTUP : data.replica || 'server',
  };
  const lines = [...state.lines, entry];
  return { ...state, lines: lines.length > MAX_LINES ? lines.slice(lines.length - MAX_LINES) : lines, next: state.next + 1 };
}

/** Lines of one source ('' = all), then those matching the search (case ignored). */
export function visibleLines(lines, source, query) {
  const q = (query || '').toLowerCase();
  return lines.filter((l) => (!source || l.node_id === source) && (!q || l.message.toLowerCase().includes(q)));
}

/** The sources seen so far, startup first, for the source selector. */
export function sourcesOf(lines) {
  const seen = [...new Set(lines.map((l) => l.node_id))];
  return [...seen.filter((s) => s === STARTUP), ...seen.filter((s) => s !== STARTUP).sort()];
}

/** The lines as a text file to download: time, source and message per line. */
export function asText(lines) {
  return lines.map((l) => `${l.timestamp || ''}\t${l.node_id}\t${l.message}`).join('\n') + (lines.length ? '\n' : '');
}

export const PHASE_LABEL = { connecting: 'Connecting', startup: 'Starting', live: 'Live', ended: 'Ended' };
