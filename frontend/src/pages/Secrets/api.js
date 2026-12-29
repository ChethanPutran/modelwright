// Secrets screen calls (d21 "Secrets"): secrets are planned; stage labels, runs and the project name come from
// existing routes.
import { apiService } from '../../services/api';
import { getProjectId } from '../../services/project.js';

const path = (name) => `/secrets/${encodeURIComponent(name)}`;

export const loadSecrets = async () => {
  const [secrets, usage, catalog, projects, runs, kinds] = await Promise.all([
    apiService.request('/secrets'),
    apiService.request('/secrets/usage', { params: { limit: 8 } }),
    apiService.getStageCatalog(),
    apiService.listProjects(),
    apiService.listExecutions(50),
    apiService.request('/secrets/types'),
  ]);
  const project = (projects || []).find((p) => p.id === getProjectId());
  return {
    secrets,
    usage,
    stages: (catalog?.stages || []).map((s) => ({ id: s.id, label: s.name || s.id })),
    projectName: project?.name || getProjectId(),
    runs: runs?.executions || [],
    kinds: kinds || [],
  };
};

export const createSecret = (body) => apiService.request('/secrets', { method: 'POST', data: body });
export const updateSecret = (name, body) => apiService.request(path(name), { method: 'PATCH', data: body });
export const rotateSecret = (name, value) => apiService.request(`${path(name)}/rotate`, { method: 'POST', data: { value } });
export const deleteSecret = (name) => apiService.request(path(name), { method: 'DELETE' });
