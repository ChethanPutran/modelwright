// Model registry calls (d21 "Models", "Export", "ModelCard"; contracts in backend api/planned/ship.py).
import { apiService } from '../../services/api';

const enc = encodeURIComponent;
const versionPath = (name, version) => `/models/${enc(name)}/versions/${enc(version)}`;

export const listModels = (params) => apiService.request('/models', { params });
export const getModel = (name) => apiService.request(`/models/${enc(name)}`);
export const getModelVersion = (name, version) => apiService.request(versionPath(name, version));
export const updateModelVersion = (name, version, data) =>
  apiService.request(versionPath(name, version), { method: 'PATCH', data });

/** The Register Model and Add Version dialogs' fields. */
export const getModelCreateForm = () => apiService.request('/models/forms/create');
export const getVersionForm = () => apiService.request('/models/forms/version');
export const createModel = (data) => apiService.request('/models', { method: 'POST', data });
export const addModelVersion = (name, data) => apiService.request(`/models/${enc(name)}/versions`, { method: 'POST', data });
/** Delete a version or the whole model from the registry (409 while deployed); the files are kept. */
export const deleteModel = (name) => apiService.request(`/models/${enc(name)}`, { method: 'DELETE' });
export const deleteModelVersion = (name, version) => apiService.request(versionPath(name, version), { method: 'DELETE' });

export const getExportFormats = (name, version) => apiService.request(`${versionPath(name, version)}/export-formats`);
export const startExport = (name, version, data) =>
  apiService.request(`${versionPath(name, version)}/exports`, { method: 'POST', data });

export const getModelCard = (name, version) => apiService.request(`${versionPath(name, version)}/card`);
export const saveModelCard = (name, version, data) =>
  apiService.request(`${versionPath(name, version)}/card`, { method: 'PUT', data });
export const modelCardPdf = (name, version) =>
  apiService.request(`${versionPath(name, version)}/card.pdf`, { responseType: 'blob' });

// Existing endpoints the screen uses.
export const getLineage = (uri, direction) => apiService.getLineage(uri, direction);
export const downloadArtifact = (uri) => apiService.downloadArtifact(uri);
export const deployModel = (modelPath) => apiService.createDeploymentJob({ modelPath, autoExecute: true });
