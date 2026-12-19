// Evaluation report calls (d21 "Evaluation"; contracts in backend api/planned/ship.py).
import { apiService } from '../../services/api';

const enc = encodeURIComponent;

export const listReports = (params = {}) => apiService.request('/evaluation/reports', { params: { limit: 50, ...params } });
export const getReport = (reportId, compareTo) =>
  apiService.request(`/evaluation/reports/${enc(reportId)}`, { params: compareTo ? { compare_to: compareTo } : {} });
export const listMistakes = (reportId, params = {}) =>
  apiService.request(`/evaluation/reports/${enc(reportId)}/mistakes`, { params: { limit: 20, ...params } });
export const reportPdf = (reportId) =>
  apiService.request(`/evaluation/reports/${enc(reportId)}/pdf`, { responseType: 'blob' });

/** A sample thumbnail as a Blob; `imageUrl` is the report's API path (/api/v1/...). */
