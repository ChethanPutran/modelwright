// Compute screen calls (d21 "Compute", api/planned/admin.py).
import { apiService } from '../../services/api';

export const getBackends = () => apiService.request('/compute/backends');
export const getMachines = () => apiService.request('/compute/machines');
export const getUtilization = (metric = 'gpu', hours = 24, machineId = null) =>
  apiService.request('/compute/utilization', { params: { metric, hours, ...(machineId ? { machine_id: machineId } : {}) } });
export const getCosts = (month) => apiService.request('/compute/costs', { params: month ? { month } : undefined });
export const getQueue = () => apiService.request('/compute/queue');
export const registerMachine = () => apiService.request('/compute/machines/registrations', { method: 'POST' });
export const listRegistrations = () => apiService.request('/compute/machines/registrations');
export const revokeRegistration = (id) =>
  apiService.request(`/compute/machines/registrations/${encodeURIComponent(id)}`, { method: 'DELETE' });
export const renameMachine = (id, name) =>
  apiService.request(`/compute/machines/${encodeURIComponent(id)}`, { method: 'PATCH', data: { name } });
export const removeMachine = (id) => apiService.request(`/compute/machines/${encodeURIComponent(id)}`, { method: 'DELETE' });
// One machine (D28): its workers, live steps and checks, and a page of the steps that ran on it.
export const getMachine = (id) => apiService.request(`/compute/machines/${encodeURIComponent(id)}`);
export const getMachineSteps = (id, params) => apiService.request(`/compute/machines/${encodeURIComponent(id)}/steps`, { params });
// The end of a worker's log, read by its machine's agent (D28 phase 3); the server picks how many lines by default.
export const getWorkerLog = (id, unit) => apiService.request(`/compute/machines/${encodeURIComponent(id)}/workers/${encodeURIComponent(unit)}/log`);
// Cloud GPU machines the platform starts workers on (SSH target): GET/POST /compute/cloud/machines.
export const getCloudTargets = () => apiService.request('/compute/cloud/targets');
export const listCloudMachines = () => apiService.request('/compute/cloud/machines');
export const provisionCloudMachine = (body) => apiService.request('/compute/cloud/machines', { method: 'POST', data: body });
export const terminateCloudMachine = (id) =>
  apiService.request(`/compute/cloud/machines/${encodeURIComponent(id)}`, { method: 'DELETE' });
// Compute nodes and their worker plans (D23): GET/POST /compute/nodes, PUT .../units, unit actions, runtimes.
const node = (id) => `/compute/nodes/${encodeURIComponent(id)}`;
export const checkReachability = () => apiService.request('/compute/machines/reachability', { method: 'POST' });
export const getProjects = () => apiService.listProjects();
export const getNodes = () => apiService.request('/compute/nodes');
export const getDiscoveredNodes = () => apiService.request('/compute/nodes/discovered');
export const getRuntimes = () => apiService.request('/compute/runtimes');
export const addNode = (body) => apiService.request('/compute/nodes', { method: 'POST', data: body });
export const editNode = (id, body) => apiService.request(node(id), { method: 'PATCH', data: body });
export const removeNode = (id) => apiService.request(node(id), { method: 'DELETE' });
export const setUnits = (id, units) => apiService.request(`${node(id)}/units`, { method: 'PUT', data: units });
export const unitAction = (id, name, action) =>
  apiService.request(`${node(id)}/units/${encodeURIComponent(name)}/actions`, { method: 'POST', data: { action } });
