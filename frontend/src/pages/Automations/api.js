// Calls of the Automations screen (d21 "Automations"; contracts in api/schemas/automations.py).
import { apiService } from '../../services/api';

const path = (id) => `/automations/${encodeURIComponent(id)}`;

export const getCatalog = () => apiService.request('/automations/catalog');
/** Ready-made drafts (trigger, conditions, actions) to start an automation from. */
export const getTemplates = () => apiService.request('/automations/templates');
export const listAutomations = () => apiService.request('/automations');
export const getAutomation = (id) => apiService.request(path(id));
export const listRuns = (id, limit = 20) => apiService.request(`${path(id)}/runs`, { params: { limit } });
export const createAutomation = (body) => apiService.request('/automations', { method: 'POST', data: body });
export const saveAutomation = (id, body) => apiService.request(path(id), { method: 'PUT', data: body });
export const toggleAutomation = (id, enabled) => apiService.request(path(id), { method: 'PATCH', data: { enabled } });
export const deleteAutomation = (id) => apiService.request(path(id), { method: 'DELETE' });
export const runNow = (id) => apiService.request(`${path(id)}/runs`, { method: 'POST' });
export const listDatasets = () => apiService.listDatasets();
export const listDeployments = () => apiService.request('/deployment/deployments', { params: { limit: 50 } });
export const listPipelines = () => apiService.request('/pipelines/definitions');

/** The write body (AutomationWrite) for an automation being edited. */
export const toWrite = (a, baseRevision) => ({
  name: a.name,
  enabled: a.enabled,
  trigger: { type: a.trigger.type, config: a.trigger.config || {} },
  conditions: a.conditions.map((c) => ({ type: c.type, config: c.config || {} })),
  actions: a.actions.map((c) => ({ type: c.type, config: c.config || {} })),
  base_revision: baseRevision ?? null,
});
