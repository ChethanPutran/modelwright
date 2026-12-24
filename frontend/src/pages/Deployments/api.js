// Deployment, monitoring and rollout calls (d21 "Deployments", "Monitoring", "Rollout"; contracts in backend
// api/schemas/deployment.py, monitoring.py and rollouts.py). Containers themselves are the existing
// /deployment/containers endpoints; deleting goes through DELETE /deployment/deployments/{id}, which also handles
// cloud endpoints.
import { apiService } from '../../services/api';

const enc = encodeURIComponent;
const dep = (id) => `/deployment/deployments/${enc(id)}`;

export const listDeployments = (params) => apiService.request('/deployment/deployments', { params });
export const getDeployment = (id) => apiService.request(dep(id));
export const restartDeployment = (id) => apiService.request(`${dep(id)}/restart`, { method: 'POST' });
export const tryDeployment = (id, data) => apiService.request(`${dep(id)}/predict`, { method: 'POST', data });
// Removes the deployment: a cloud endpoint is deleted, Docker containers (and, asked, the images) are removed, a failed one is dismissed.
export const removeDeployment = (id, removeImage = false) => apiService.request(dep(id), { method: 'DELETE', params: { remove_image: removeImage } });
// Upgrade in place for rollouts (a new routing token, the image rebuilt, replicas recreated one at a time; ISS-0165).
export const upgradeDeployment = (id) => apiService.request(`${dep(id)}/routing-token`, { method: 'POST' });
export const getStageCatalog = () => apiService.getStageCatalog();

export const getMonitoring = (id, window) => apiService.request(`${dep(id)}/metrics`, { params: { window } });
export const listAlerts = (id) => apiService.request(`${dep(id)}/alerts`, { params: { limit: 20 } });
export const getAlertRules = (id) => apiService.request(`${dep(id)}/alert-rules`);
export const getAlertRuleOptions = (id) => apiService.request(`${dep(id)}/alert-rules/options`);
export const saveAlertRules = (id, rules) => apiService.request(`${dep(id)}/alert-rules`, { method: 'PUT', data: rules });

export const listRollouts = (id) => apiService.request(`${dep(id)}/rollouts`, { params: { limit: 20 } });
export const startRollout = (id, data) => apiService.request(`${dep(id)}/rollouts`, { method: 'POST', data });
export const getRollout = (rolloutId) => apiService.request(`/rollouts/${enc(rolloutId)}`);
export const getRolloutMetrics = (rolloutId, metric) =>
  apiService.request(`/rollouts/${enc(rolloutId)}/metrics`, { params: { metric } });
export const controlRollout = (rolloutId, action) =>
  apiService.request(`/rollouts/${enc(rolloutId)}/${enc(action)}`, { method: 'POST' });

// The registered model behind a deployment (candidate versions for a rollout).
export const getModel = (name) => apiService.request(`/models/${enc(name)}`);

// Per-user API keys, stop and start, stored inputs (D26 §5).
export const listKeys = (id) => apiService.request(`${dep(id)}/keys`);
export const createKey = (id, data) => apiService.request(`${dep(id)}/keys`, { method: 'POST', data });
export const revokeKey = (id, keyId) => apiService.request(`${dep(id)}/keys/${enc(keyId)}`, { method: 'DELETE' });
export const stopDeployment = (id) => apiService.request(`${dep(id)}/stop`, { method: 'POST' });
export const startDeployment = (id) => apiService.request(`${dep(id)}/start`, { method: 'POST' });
// Limits, CORS and stored inputs of a running deployment (ISS-0552): only the changed settings are sent.
export const updatePolicy = (id, data) => apiService.request(`${dep(id)}/policy`, { method: 'PATCH', data });
export const getStoredInputs = (id, limit = 50) => apiService.request(`${dep(id)}/inputs`, { params: { limit } });
