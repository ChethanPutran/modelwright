// Calls of the notifications popover (d21 "Notifications"; contracts in api/planned/home_build.py).
import { apiService } from '../../services/api';

export const getCounts = () => apiService.request('/notifications/counts');
export const listNotifications = (filter, cursor = null, limit = 20) =>
  apiService.request('/notifications', { params: { filter, limit, ...(cursor ? { cursor } : {}) } });
export const markRead = (id, read = true) =>
  apiService.request(`/notifications/${encodeURIComponent(id)}`, { method: 'PATCH', data: { read } });
export const markAllRead = (filter) => apiService.request('/notifications/read-all', { method: 'POST', params: { filter } });
export const getNotificationSettings = () => apiService.request('/notification-settings');
/** Turn kinds on or off: `{ kind: boolean }`; resolves to the whole settings list. */
export const saveNotificationSettings = (kinds) => apiService.request('/notification-settings', { method: 'PUT', data: { kinds } });
