// Calls of the pipeline canvas for saved pipelines and the assistant (d21 "Workspace" and "Assistant"; contracts in
// api/schemas/pipelines.py and api/schemas/assistant.py).
import { apiService } from '../../../../services/api';

const definition = (id) => `/pipelines/definitions/${encodeURIComponent(id)}`;

export const createDefinition = (name, document) =>
  apiService.request('/pipelines/definitions', { method: 'POST', data: { name, document, base_revision: null } });
export const getDefinition = (id) => apiService.request(definition(id));
export const getDefinitionCode = (id, format = 'yaml') => apiService.request(`${definition(id)}/code?format=${format}`);
export const saveDefinition = (d) =>
  apiService.request(definition(d.id), { method: 'PUT', data: { name: d.name, document: d.document, base_revision: d.revision } });

// The assistant's calls are Model Studio's (one conversation API for both canvases).
export { getConversation, patchProposal, sendMessage, startConversation, streamMessage } from '../../../ModelStudio/api.js';

export const listDefinitions = () => apiService.request('/pipelines/definitions');
/** Delete a saved pipeline; its runs are kept. */
export const deleteDefinition = (id, force = false) => apiService.request(definition(id), { method: 'DELETE', params: force ? { force: true } : undefined });
