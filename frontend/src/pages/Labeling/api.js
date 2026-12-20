// Calls of the Labeling screen (d21 "Labeling"). Planned endpoints answer with their contract example.
import { apiService } from '../../services/api';
import { saveBlob } from '../../utils/download';

const task = (id) => `/labeling-tasks/${encodeURIComponent(id)}`;

export const listTasks = () => apiService.request('/labeling-tasks');
export const getTask = (id) => apiService.request(task(id));
export const getQueue = (id) => apiService.request(`${task(id)}/queue`, { params: { limit: 10 } });
export const getItem = (id, itemId) => apiService.request(`${task(id)}/items/${encodeURIComponent(itemId)}`);
export const submitAnnotation = (id, itemId, body) =>
  apiService.request(`${task(id)}/items/${encodeURIComponent(itemId)}/annotations`, { method: 'POST', data: body });
export const deleteAnnotation = (id, annotationId) =>
  apiService.request(`${task(id)}/annotations/${encodeURIComponent(annotationId)}`, { method: 'DELETE' });
export const skipItem = (id, itemId) => apiService.request(`${task(id)}/items/${encodeURIComponent(itemId)}/skip`, { method: 'POST' });
export const getDisagreements = (id) => apiService.request(`${task(id)}/disagreements`, { params: { limit: 50 } });
export const saveVersion = (id, body) => apiService.request(`${task(id)}/dataset-versions`, { method: 'POST', data: body });

/** Download the annotations in one of the task's export formats. */
export async function exportAnnotations(id, format) {
  const blob = await apiService.request(`${task(id)}/export`, { params: { format }, responseType: 'blob' });
  saveBlob(blob, `labels-${id}-${format}`);
  return blob;
}

/** The New Labeling Task dialog's fields. */
export const getTaskCreateForm = () => apiService.request('/labeling-tasks/forms/create');
export const createTask = (body) => apiService.request('/labeling-tasks', { method: 'POST', data: body });
/** Delete the task with its items and annotations (dataset versions saved from it are kept). */
export const deleteTask = (id) => apiService.request(task(id), { method: 'DELETE' });
/** The Edit Labeling Task dialog's fields, and the edit (name, question, classes appended). */
export const getTaskEditForm = () => apiService.request('/labeling-tasks/forms/edit');
export const updateTask = (id, body) => apiService.request(task(id), { method: 'PATCH', data: body });
