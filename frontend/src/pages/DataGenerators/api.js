// Calls of the Generators screens (D25; contracts in api/schemas/data_generators.py).
import { apiService } from '../../services/api';

const path = (id) => `/data-generators/${encodeURIComponent(id)}`;

export const listKinds = () => apiService.request('/data-generators/kinds');
export const listVerifiers = () => apiService.request('/data-generators/verifiers');
export const listGenerators = () => apiService.request('/data-generators');
export const getGenerator = (id) => apiService.request(path(id));
export const createGenerator = (name, document) => apiService.request('/data-generators', { method: 'POST', data: { name, document } });
export const saveGenerator = (g) =>
  apiService.request(path(g.id), { method: 'PUT', data: { name: g.name, document: g.document, base_revision: g.revision } });
export const deleteGenerator = (id, force = false) => apiService.request(path(id), { method: 'DELETE', params: force ? { force: true } : undefined });
/** Generate and verify a few rows of the document as edited (saved or not). */
export const previewGenerator = (id, document, rows) => apiService.request(`${path(id)}/previews`, { method: 'POST', data: { document, rows } });
/** Requests, tokens and the most a run of `rows` rows can cost, for kinds that call a model. */
export const estimateRun = (id, rows) => apiService.request(`${path(id)}/estimate`, { params: { rows } });
export const listDatasets = () => apiService.listDatasets();
export const startRun = (id, body) => apiService.request(`${path(id)}/runs`, { method: 'POST', data: body });
export const listRuns = (id) => apiService.request(`${path(id)}/runs`);
export const getReport = (id, executionId) => apiService.request(`${path(id)}/runs/${encodeURIComponent(executionId)}/report`);
/** A seeded random sample of a run's rows for spot checks: each row with its key and whether it is excluded. */
export const getSample = (id, executionId, rows, seed) =>
  apiService.request(`${path(id)}/runs/${encodeURIComponent(executionId)}/sample`, { params: { rows, seed } });
/** Add (or with `remove`, take off) row keys on the generator's exclusion list; saves a new revision. */
export const updateExclusions = (id, keys, baseRevision, remove = false) =>
  apiService.request(`${path(id)}/exclusions`, { method: 'POST', data: { keys, base_revision: baseRevision, remove } });
/** Train on synthetic, test on real: the run's rows against a real dataset (body: dataset_id, target, task, test_share). */
export const evaluateUtility = (id, executionId, body) =>
  apiService.request(`${path(id)}/runs/${encodeURIComponent(executionId)}/utility`, { method: 'POST', data: body });
/** Pause, resume or stop a run (the run controls of any execution). */
export const controlRun = (executionId, action) => apiService.controlExecution(executionId, action);

/** URL of a preview's sample file (a picture or a clip), for ApiImage / ApiAudio: a plain src would send no token. */
export const previewFileUrl = (id, previewId, file) =>
  `${apiService.client.defaults.baseURL}${path(id)}/previews/${encodeURIComponent(previewId)}/files/${encodeURIComponent(file)}`;
