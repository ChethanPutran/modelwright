// Calls of the dataset screens (d21 "Datasets" and "DatasetExplorer").
import { apiService } from '../../services/api';

const ds = (id) => `/datasets/${encodeURIComponent(id)}`;

/** Uploaded datasets (existing endpoint). */
export const listDatasets = () => apiService.request('/datasets');
/** One dataset with its version and counts. */
export const getDataset = (id) => apiService.request(ds(id));
/** Class balance, splits, image sizes and histograms of a version. */
export const getStatistics = (id, version) => apiService.request(`${ds(id)}/statistics`, { params: { version } });
/** Quality checks of a version. */
export const getQuality = (id, version) => apiService.request(`${ds(id)}/quality`, { params: { version } });
/** The samples behind one quality check. */
export const getQualityItems = (id, checkId, version, cursor) =>
  apiService.request(`${ds(id)}/quality/${encodeURIComponent(checkId)}/items`, { params: { version, cursor, limit: 50 } });
/** Versions, newest first. */
export const getVersions = (id) => apiService.request(`${ds(id)}/versions`);
/** Rows added and removed and schema changes of a version against another (default its parent). */
export const getVersionDiff = (id, version, against) =>
  apiService.request(`${ds(id)}/versions/${encodeURIComponent(version)}/diff`, { params: { against } });
/** A page of samples, optionally of one label. */
export const getSamples = (id, { version, label, variant, cursor } = {}) =>
  apiService.request(`${ds(id)}/samples`, { params: { version, label: label || undefined, variant: variant || undefined, cursor, limit: 60 } });
/** A page of the episodes of a dataset of episodes. */
export const getEpisodes = (id, version, cursor) =>
  apiService.request(`${ds(id)}/episodes`, { params: { version, cursor: cursor || undefined } });
/** One episode with its steps (action, reward, observation, picture). */
export const getEpisode = (id, version, episode) => apiService.request(`${ds(id)}/episodes/${episode}`, { params: { version } });
/** Files and first records (existing endpoint). */
export const getDetails = (id) => apiService.request(`${ds(id)}/details`);

/** The first rows of a table or time series version ({ columns, rows, message }). */
export const getRows = (id, { version, variant, limit = 200 } = {}) =>
  apiService.request(`${ds(id)}/rows`, { params: { version, variant: variant || undefined, limit } });

/** Column types, gaps, distributions, correlations, time structure or text lengths of a table, time series or text version. */
export const getProfile = (id, version) => apiService.request(`${ds(id)}/profile`, { params: { version } });
/** Choose the column to predict ({ column: null } clears it); statistics then show its balance, baseline and leakage. */
export const setTarget = (id, version, { column, task = 'auto' }) =>
  apiService.request(`${ds(id)}/target`, { method: 'PUT', params: { version }, data: { column, task } });
/** Suggested charts for exploring a version, by what it holds: generic chart specs (bar, box, scatter, line). */
export const getEda = (id, version) => apiService.request(`${ds(id)}/eda`, { params: { version } });
