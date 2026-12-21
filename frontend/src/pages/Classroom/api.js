// Classroom screen calls (d21 "Classroom", api/planned/admin.py). The roster uses the existing project members route.
import { apiService } from '../../services/api';
import { getProjectId } from '../../services/project.js';

const id = (v) => encodeURIComponent(v);

export const getClassroom = () => apiService.request('/classroom');
export const loadAssignment = async (assignmentId, limit = 8) => {
  const [assignment, students, results] = await Promise.all([
    apiService.request(`/classroom/assignments/${id(assignmentId)}`),
    apiService.request(`/classroom/assignments/${id(assignmentId)}/students`, { params: { limit, sort: 'status' } }),
    apiService.request(`/classroom/assignments/${id(assignmentId)}/results`, { params: { limit: 10 } }),
  ]);
  return { assignment, students, results };
};
export const getRoster = () => apiService.listProjectMembers(getProjectId());
export const getCourseBundles = () => apiService.request('/classroom/bundles');
export const publishBundle = (body) => apiService.request('/classroom/bundles', { method: 'POST', data: body });
export const bundleDownloadPath = (exportId) => `/bundles/exports/${id(exportId)}/download`;
export const setupClassroom = (body) => apiService.request('/classroom', { method: 'PUT', data: body });
