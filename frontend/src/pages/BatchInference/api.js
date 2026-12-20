// Batch inference calls (d21 "BatchInference"): the existing job endpoints plus the planned live summary and
// prediction rows (contracts in backend api/planned/ship.py).
import { apiService } from '../../services/api';

const enc = encodeURIComponent;

/** Batch inference jobs of the project, newest first (planned GET /batch-inference/jobs, a page of list items). */
export const listBatchJobs = () => apiService.request('/batch-inference/jobs', { params: { limit: 50 } });
export const getBatchSummary = (jobId) => apiService.request(`/batch-inference/jobs/${enc(jobId)}/summary`);
export const listPredictions = (jobId, params = {}) =>
  apiService.request(`/batch-inference/jobs/${enc(jobId)}/predictions`, { params: { limit: 20, ...params } });
export const createBatchJob = (config) =>
  apiService.request('/batch-inference/add', { method: 'POST', data: { config, auto_execute: true } });
export const renameBatchJob = (jobId, name) => apiService.request(`/batch-inference/jobs/${enc(jobId)}`, { method: 'PATCH', data: { name } });
export const deleteBatchJob = (jobId) => apiService.request(`/batch-inference/jobs/${enc(jobId)}`, { method: 'DELETE' });
export const controlJob = (jobId, action) => apiService.controlJob(jobId, action);
export const downloadArtifact = (uri) => apiService.downloadArtifact(uri);
export const getStageCatalog = () => apiService.getStageCatalog();
export const listArtifacts = () => apiService.listArtifacts(500);
