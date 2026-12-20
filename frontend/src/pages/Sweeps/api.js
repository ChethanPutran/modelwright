// Calls of the Sweeps screen (d21 "Sweeps"). Planned endpoints answer with their contract example.
import { apiService } from '../../services/api';

const sweep = (id) => `/sweeps/${encodeURIComponent(id)}`;

export const listSweeps = () => apiService.request('/sweeps');
export const getSweep = (id) => apiService.request(sweep(id));
export const getTrials = (id) => apiService.request(`${sweep(id)}/trials`);
/** Pause, resume or stop the sweep. */
export const controlSweep = (id, action) => apiService.request(`${sweep(id)}/${action}`, { method: 'POST' });
/** Run the recipe with the best trial's settings. */
export const trainBest = (id) => apiService.request(`${sweep(id)}/train-best`, { method: 'POST' });
/** The New Sweep dialog's fields. */
export const getSweepCreateForm = () => apiService.request('/sweeps/forms/create');
export const createSweep = (body) => apiService.request('/sweeps', { method: 'POST', data: body });
/** Delete an ended sweep with its trials (409 while it runs). */
export const deleteSweep = (id) => apiService.request(sweep(id), { method: 'DELETE' });
/** The Rename Sweep dialog's field, and the rename. */
export const getSweepRenameForm = () => apiService.request('/sweeps/forms/rename');
export const renameSweep = (id, body) => apiService.request(sweep(id), { method: 'PATCH', data: body });
