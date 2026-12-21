// Calls of the Federated screen (d21 "Federated"): simulated sites trained in the backend process.
import { apiService } from '../../services/api';

const job = (id) => `/federated-jobs/${encodeURIComponent(id)}`;

export const getOptions = () => apiService.request('/federated/options');
export const listJobs = () => apiService.request('/federated-jobs');
export const getJob = (id) => apiService.request(job(id));
export const getRounds = (id) => apiService.request(`${job(id)}/rounds`);
export const getContributions = (id, round) => apiService.request(`${job(id)}/rounds/${round}/contributions`);
export const saveSettings = (id, settings) => apiService.request(`${job(id)}/settings`, { method: 'PATCH', data: settings });
export const controlJob = (id, action) => apiService.request(`${job(id)}/${action}`, { method: 'POST' });
export const createJob = (body) => apiService.request('/federated-jobs', { method: 'POST', data: body });
