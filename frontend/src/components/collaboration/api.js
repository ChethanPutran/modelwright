// Calls of comments and notes on project objects (ISS-0277, ISS-0230; contracts in api/schemas/comments.py).
// A target is { kind, id } with kind run, model_version, pipeline, dataset, deployment, model_graph or project.
import { apiService } from '../../services/api';

export const listComments = (target, status = 'all') =>
  apiService.request('/comments', { params: { target_kind: target.kind, target_id: target.id, status, limit: 200 } });
export const createComment = (target, text, parentId = null) =>
  apiService.request('/comments', { method: 'POST', data: parentId ? { text, parent_id: parentId } : { target: { kind: target.kind, id: target.id }, text } });
export const updateComment = (id, patch) => apiService.request(`/comments/${encodeURIComponent(id)}`, { method: 'PATCH', data: patch });
export const deleteComment = (id) => apiService.request(`/comments/${encodeURIComponent(id)}`, { method: 'DELETE' });

const notePath = (target) => `/notes/${encodeURIComponent(target.kind)}/${encodeURIComponent(target.id)}`;
export const getNote = (target) => apiService.request(notePath(target));
export const putNote = (target, markdown, baseRevision) =>
  apiService.request(notePath(target), { method: 'PUT', data: { markdown, base_revision: baseRevision } });

/** The people a comment of the current project can mention: [{ user_id, name, email, role, handle }]. */
export const listMentionable = () => apiService.request('/comments/mentionable');
