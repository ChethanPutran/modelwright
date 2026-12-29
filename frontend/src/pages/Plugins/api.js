// Plugins screen calls (d21 "Plugins", api/planned/admin.py).
import { apiService } from '../../services/api';

export const getPlugins = () => apiService.request('/plugins');
export const installPlugin = (source) => apiService.request('/plugins', { method: 'POST', data: { source } });
export const updatePlugin = (id, body) => apiService.request(`/plugins/${encodeURIComponent(id)}`, { method: 'PATCH', data: body });
/** Start replacing an outdated copy with the one that ships with the platform; getPlugins tells how it goes. */
export const updatePluginCopy = (id) => apiService.request(`/plugins/${encodeURIComponent(id)}/update`, { method: 'POST' });
export const uninstallPlugin = (id) => apiService.request(`/plugins/${encodeURIComponent(id)}`, { method: 'DELETE' });
/** The plugins that ship with the platform: whether each is installed, can be from here, or is being. */
export const getAvailablePlugins = () => apiService.request('/plugins/available');
/** Start installing one of them; getAvailablePlugins tells how it goes. */
export const installAvailablePlugin = (name) => apiService.request(`/plugins/available/${encodeURIComponent(name)}/install`, { method: 'POST' });
