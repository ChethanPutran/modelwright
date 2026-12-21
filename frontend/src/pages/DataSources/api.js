// Calls of the Data sources screen (d21 "DataSources"). Planned endpoints answer with their contract example.
import { apiService } from '../../services/api';

const src = (id) => `/data-sources/${encodeURIComponent(id)}`;

export const getProviders = () => apiService.request('/data-sources/providers');
export const getConnections = () => apiService.request('/data-sources/connections');
export const getConnectionForm = () => apiService.request('/data-sources/forms/connection');
export const createConnection = (body) => apiService.request('/data-sources/connections', { method: 'POST', data: body });
export const updateConnection = (id, body) => apiService.request(`/data-sources/connections/${encodeURIComponent(id)}`, { method: 'PATCH', data: body });
export const deleteConnection = (id) => apiService.request(`/data-sources/connections/${encodeURIComponent(id)}`, { method: 'DELETE' });
export const getFilters = (providerId, { q, type }) => apiService.request(`${src(providerId)}/filters`, { params: { q: q || undefined, type } });
export const searchHub = (providerId, { q, type, sort, filters, cursor }) => apiService.request(`${src(providerId)}/search`, {
  params: { q: q || undefined, type, sort, filters: filters.length ? filters.join(',') : undefined, cursor, limit: 20 },
});
export const getHubDetails = (providerId, ref) => apiService.request(`${src(providerId)}/details`, { params: { ref } });
/** Start an import (202 with a job id). */
export const startImport = (providerId, body) => apiService.request(`${src(providerId)}/imports`, { method: 'POST', data: body });
export const listDatasets = () => apiService.request('/datasets');
/** The project's secrets (names and the stages each may be read by), for the import's access token. */
export const listSecrets = () => apiService.request('/secrets');
/** One page of the folders and files at `path` (relative to the connection's root) of a storage connection. */
export const browseConnection = (id, { path, cursor }) => apiService.request(
  `/data-sources/connections/${encodeURIComponent(id)}/objects`, { params: { path: path || undefined, cursor } },
);
/** Copy the picked files and folders of a connection into a dataset (202 with a job id). */
export const importFromConnection = (id, body) => apiService.request(
  `/data-sources/connections/${encodeURIComponent(id)}/imports`, { method: 'POST', data: body },
);
