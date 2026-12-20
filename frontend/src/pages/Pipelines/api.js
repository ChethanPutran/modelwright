import { apiService } from '../../services/api';

export const listPipelines = () => apiService.request('/pipelines/definitions');
/** Everything that belongs to one saved pipeline (GET /pipelines/definitions/{id}/overview, D22 §7.2). */
export const getPipelineOverview = (id) => apiService.request(`/pipelines/definitions/${encodeURIComponent(id)}/overview`);
