// Calls of the Data pipeline screens (d21 "DataPipeline"; contracts in api/schemas/data_pipelines.py).
import { apiService } from '../../services/api';

const path = (id) => `/data-pipelines/${encodeURIComponent(id)}`;

export const listSteps = () => apiService.request('/data-pipelines/steps');
export const listFrameworks = () => apiService.request('/data-pipelines/frameworks');
export const listDataPipelines = () => apiService.request('/data-pipelines');
export const getDataPipeline = (id) => apiService.request(path(id));
export const getYaml = (id) => apiService.request(`${path(id)}/yaml`);
export const getCode = (name, document) => apiService.request('/data-pipelines/code', { method: 'POST', data: { name, document } });
export const createDataPipeline = (name) =>
  apiService.request('/data-pipelines', { method: 'POST', data: { name, document: { nodes: [], edges: [] }, base_revision: null } });
export const saveDataPipeline = (p) =>
  apiService.request(path(p.id), { method: 'PUT', data: { name: p.name, document: p.document, base_revision: p.revision } });
export const runPreview = (id, nodeId, sampleRows) =>
  apiService.request(`${path(id)}/previews`, { method: 'POST', data: { node_id: nodeId, sample_rows: sampleRows } });
/** Columns reaching a step, from the document as edited (saved or not). */
export const listInputColumns = (document, nodeId) =>
  apiService.request('/data-pipelines/columns', { method: 'POST', data: { document, node_id: nodeId } });
export const deleteDataPipeline = (id, force = false) => apiService.request(path(id), { method: 'DELETE', params: force ? { force: true } : undefined });
export const buildDataset = (id) => apiService.request(`${path(id)}/builds`, { method: 'POST' });

/** URL of a preview's sample file (a picture or a clip), for ApiImage / ApiAudio: a plain src would send no token. */
export const previewFileUrl = (id, previewId, file) =>
  `${apiService.client.defaults.baseURL}${path(id)}/previews/${encodeURIComponent(previewId)}/files/${encodeURIComponent(file)}`;
export const listDatasets = () => apiService.listDatasets();
