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
/** Pause, resume or stop a run (the run controls of any execution). */
export const controlRun = (executionId, action) => apiService.controlExecution(executionId, action);

/** URL of a preview's sample file (an image), for <img src>. */
export const previewFileUrl = (id, previewId, file) =>
  `${apiService.client.defaults.baseURL}${path(id)}/previews/${encodeURIComponent(previewId)}/files/${encodeURIComponent(file)}`;
