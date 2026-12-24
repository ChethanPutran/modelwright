// Plugins screen calls (d21 "Plugins", api/planned/admin.py).
import { apiService } from '../../services/api';

export const getPlugins = () => apiService.request('/plugins');
export const installPlugin = (source) => apiService.request('/plugins', { method: 'POST', data: { source } });
export const updatePlugin = (id, body) => apiService.request(`/plugins/${encodeURIComponent(id)}`, { method: 'PATCH', data: body });
/** The first-party plugins that can be installed, whether each is installed and the commands that install it. */
export const getAvailablePlugins = () => apiService.request('/plugins/available');
