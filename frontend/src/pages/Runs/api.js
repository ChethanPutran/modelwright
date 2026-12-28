// Calls of the run screens (Logs, Checkpoints, Failed run, Lineage, Compare). Contracts: docs/design/d21 "Data and
// training".
import { apiService } from '../../services/api';
import { saveBlob } from '../../utils/download';

const run = (id) => `/pipelines/executions/${encodeURIComponent(id)}`;

/** Recent runs with their steps (existing endpoint). */
/** The runs of the project, newest first: `limit` of them after the first `offset` (a page of the list). */
export const listRuns = (limit = 50, offset = 0) =>
  apiService.request('/pipelines/executions', { params: offset ? { limit, offset } : { limit } }).then((d) => d?.executions || []);

/** Per step: lines, warnings and errors. */
export const getLogSummary = (id) => apiService.request(`${run(id)}/log-summary`);

/** One page of structured log lines; `cursor` a<line> / b<line>, or `around` a line. */
export const getLogEntries = (id, { nodeId, levels, cursor, around, limit = 500 } = {}) =>
  apiService.request(`${run(id)}/log-entries`, {
    params: { node_id: nodeId || undefined, levels: levels || undefined, cursor, around, limit },
  });

/** Line numbers whose message contains `q`. */
export const searchLogs = (id, q, { nodeId, levels } = {}) =>
  apiService.request(`${run(id)}/log-search`, { params: { q, node_id: nodeId || undefined, levels: levels || undefined } });

/** The run's log (or one step's) as a text file, saved by the browser. */
export async function downloadLogs(id, nodeId) {
  const blob = await apiService.request(`${run(id)}/logs/download`, {
    params: { node_id: nodeId || undefined }, responseType: 'blob',
  });
  saveBlob(blob, `run-${String(id).slice(0, 8)}${nodeId ? `-${nodeId}` : ''}.log`);
}

/** Whether an artifact still matches what it was made from: { status, changes: [{ input, status, result, reasons }] }. */
export const getArtifactStatus = (uri) => apiService.request('/pipelines/lineage/status', { params: { uri } });
/** What was made from an artifact, each with a status: { nodes: [{ uri, kind, label, status }], edges: [...] }. */
export const getImpact = (uri) => apiService.request('/pipelines/lineage/impact', { params: { uri } });
/** Two runs step by step: which settings changed first (GET /pipelines/executions/{id}/diff?other=). */
export const getRunDiff = (id, other) => apiService.request(`${run(id)}/diff`, { params: { other } });

/** One run's snapshot with its number, starter and previous run (planned RunDetail). */
export const getRun = (id) => apiService.request(run(id));
/** Chart points: { metrics: { node_id: { metric: [[step, value], ...] } } }. */
export const getMetrics = (id, nodeId) => apiService.request(`${run(id)}/metrics`, { params: { node_id: nodeId || undefined } });

/** Grids of pictures the run's generative models made while they trained: { pictures: [{ node_id, step, content_url }] }. */
export const getPictures = (id) => apiService.request(`${run(id)}/pictures`);

/** What the run's plugin steps returned to be shown, with the core's viewers (D27 §6). */
export const getViews = (id) => apiService.request(`${run(id)}/views`);

/** Every checkpoint of the run's training step, kept and pruned, with the retention summary. */
export const getCheckpoints = (id, nodeId) => apiService.request(`${run(id)}/checkpoints`, { params: { node_id: nodeId || undefined } });
export const getRetention = () => apiService.request('/checkpoints/retention');
/** Save the policy; `applyToExisting` also prunes the checkpoints of the project's finished runs (the answer's `swept`). */
export const saveRetention = (policy, applyToExisting = false) =>
  apiService.request('/checkpoints/retention', { method: 'PUT', data: policy, params: applyToExisting ? { apply_to_existing: true } : undefined });
export const promoteCheckpoint = (id, checkpointId, body) =>
  apiService.request(`${run(id)}/checkpoints/${encodeURIComponent(checkpointId)}/promote`, { method: 'POST', data: body });
/** Re-run the pipeline with settings overrides, from a checkpoint, or deterministically (RerunRequest). */
export const rerun = (id, body) => apiService.request(`${run(id)}/rerun`, { method: 'POST', data: body });

/** Delete a finished run, its records and the files only it made (409 while it runs). */
export const deleteRun = (id) => apiService.request(run(id), { method: 'DELETE' });

/** Download a stored artifact (a file, or a folder as a zip). */
export async function downloadArtifact(uri, name) {
  const blob = await apiService.request('/pipelines/artifacts/download', { params: { uri }, responseType: 'blob' });
  saveBlob(blob, name);
  return blob;
}

/** Why a step failed, with a log excerpt, the machine at failure and suggested fixes. */
export const getFailure = (id, nodeId) => apiService.request(
  nodeId ? `${run(id)}/nodes/${encodeURIComponent(nodeId)}/failure` : `${run(id)}/failure`,
);
/** Resource samples of a step over time (GPU memory, utilisation, RAM). */
export const getResources = (id, nodeId) => apiService.request(`${run(id)}/nodes/${encodeURIComponent(nodeId)}/resources`);

/** What a run was made from (pinned inputs, seeds, hardware) with reproducibility checks and re-runs. */
export const getRecord = (id) => apiService.request(`${run(id)}/record`);
/** Final metrics of this run against another. */
export const compareRuns = (id, other) => apiService.request(`${run(id)}/compare`, { params: { other } });
/** The audit bundle (run record, lineage, logs, metrics, hashes) as a zip. */
export async function downloadAuditBundle(id) {
  const blob = await apiService.request(`${run(id)}/audit-bundle`, { responseType: 'blob' });
  saveBlob(blob, `audit-${String(id).slice(0, 8)}.zip`);
  return blob;
}
/** Lineage graph around an artifact uri (direction: both | up | down). */
export const getLineage = (uri, direction = 'both') => apiService.request('/pipelines/lineage', { params: { uri, direction } });
/** Stored run artifacts, optionally of one kind (model_path, checkpoint, ...). */
export const listArtifacts = (kind) => apiService.request('/pipelines/artifacts', { params: { kind } });

/** Saved comparisons of the project (newest first), optionally of one run kind. */
export const listComparisons = (kind) => apiService.request('/comparisons', { params: { kind: kind || undefined } });
export const createComparison = (body) => apiService.request('/comparisons', { method: 'POST', data: body });
export const deleteComparison = (id) => apiService.request(`/comparisons/${encodeURIComponent(id)}`, { method: 'DELETE' });

/** A page of the project's experiments, newest first: { items, next_cursor }. */
export const listExperiments = (limit = 50, cursor) => apiService.request('/experiments', { params: { limit, cursor: cursor || undefined } });
/** One experiment with its runs, each arm's means and intervals, and the differences to the baseline. */
export const getExperiment = (id) => apiService.request(`/experiments/${encodeURIComponent(id)}`);
/** Pause, resume or stop the whole experiment. */
export const controlExperiment = (id, action) => apiService.request(`/experiments/${encodeURIComponent(id)}/${action}`, { method: 'POST' });
