// Compute screen calls (d21 "Compute", api/planned/admin.py).
import { apiService } from '../../services/api';

export const getBackends = () => apiService.request('/compute/backends');
export const getMachines = () => apiService.request('/compute/machines');
export const getUtilization = (metric = 'gpu', hours = 24) => apiService.request('/compute/utilization', { params: { metric, hours } });
export const getCosts = (month) => apiService.request('/compute/costs', { params: month ? { month } : undefined });
export const getQueue = () => apiService.request('/compute/queue');
export const registerMachine = () => apiService.request('/compute/machines/registrations', { method: 'POST' });
export const listRegistrations = () => apiService.request('/compute/machines/registrations');
export const revokeRegistration = (id) =>
  apiService.request(`/compute/machines/registrations/${encodeURIComponent(id)}`, { method: 'DELETE' });
export const renameMachine = (id, name) =>
  apiService.request(`/compute/machines/${encodeURIComponent(id)}`, { method: 'PATCH', data: { name } });
export const removeMachine = (id) => apiService.request(`/compute/machines/${encodeURIComponent(id)}`, { method: 'DELETE' });
