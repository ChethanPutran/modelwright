// Team screen calls (d21 "Team"): members, tokens and invites through the /auth routes, and the open project's members.
import { apiService } from '../../services/api';
import { DEFAULT_PROJECT, getProjectId } from '../../services/project.js';

/** Only a platform admin may list the users, everyone's tokens and the invites: for others `users` is null and the tokens are their own. */
export const loadTeam = async () => {
  const [config, me] = await Promise.all([apiService.getAuthConfig(), apiService.getMe()]);
  const admin = me.role === 'admin';
  const [users, tokens, invites] = await Promise.all([
    admin ? apiService.listUsers() : null,
    apiService.listApiTokens(admin),
    admin ? apiService.request('/auth/invites') : [],
  ]);
  return { config, me, users, tokens, invites };
};

/** The open project, its members, and who its admin can still add. The default project has no members of its own: everyone is in it. */
export const loadProjectPeople = async () => {
  const id = getProjectId();
  const project = (await apiService.listProjects()).find((p) => p.id === id) || { id, name: id, role: null };
  if (id === DEFAULT_PROJECT) return { project, everyone: true, members: [], candidates: [] };
  const [members, candidates] = await Promise.all([
    apiService.listProjectMembers(id),
    project.role === 'admin' ? apiService.listProjectCandidates(id) : [],
  ]);
  const inside = new Set(members.map((m) => m.user_id));
  return { project, everyone: false, members, candidates: candidates.filter((c) => !inside.has(c.id)) };
};

export const sendInvite = (body) => apiService.request('/auth/invites', { method: 'POST', data: body });
export const resendInvite = (id) => apiService.request(`/auth/invites/${encodeURIComponent(id)}/resend`, { method: 'POST' });
export const cancelInvite = (id) => apiService.request(`/auth/invites/${encodeURIComponent(id)}`, { method: 'DELETE' });

export { inviteText } from '../../utils/invite.js';
