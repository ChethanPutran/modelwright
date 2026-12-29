// Who you are, your API tokens, and (for admins) users and everyone's tokens (ISS-0001, d17 §9).
// Roles and their meaning come from the backend (GET /auth/config, /auth/me).

import React, { useCallback, useEffect, useState } from 'react';
import {
  Alert, Box, Button, Chip, FormControlLabel, IconButton, MenuItem, Paper, Stack, Switch, Table, TableBody, TableCell,
  TableHead, TableRow, TextField, Tooltip, Typography,
} from '@mui/material';
import { DeleteOutlineOutlined, Logout } from '@mui/icons-material';
import { apiService } from '../../services/api';
import { signOutUser } from '../../services/auth.js';
import { NewTokenDialog, NewTokenShown, TokenTable } from './tokens';
import { DEFAULT_PROJECT, getProjectId, setProjectId } from '../../services/project.js';
import { useConfirm } from '../../components/ui';
import Can from '../../components/ui/Can.jsx';

const errText = (err) => (typeof err?.detail === 'string' ? err.detail : err?.message || 'Request failed');
const fmtDate = (iso) => (iso ? new Date(iso).toLocaleString() : '—');

function Users({ users, roles, me, onChange, onError }) {
  const [draft, setDraft] = useState({ name: '', role: 'viewer' });
  const add = async () => {
    try {
      await apiService.createUser({ name: draft.name.trim(), role: draft.role });
      setDraft({ name: '', role: 'viewer' });
      onChange();
    } catch (err) {
      onError(errText(err));
    }
  };
  const update = async (user, body) => {
    try {
      await apiService.updateUser(user.id, body);
      onChange();
    } catch (err) {
      onError(errText(err));
    }
  };
  return (
    <>
      <Table size="small">
        <TableHead>
          <TableRow>
            <TableCell>Name</TableCell>
            <TableCell>Signs in with</TableCell>
            <TableCell>Role</TableCell>
            <TableCell>Last seen</TableCell>
            <TableCell>Enabled</TableCell>
          </TableRow>
        </TableHead>
        <TableBody>
          {users.map((u) => {
            // The bootstrap token (API_TOKENS) acts as the local:admin user.
            const self = u.id === me.user_id || (me.via === 'env-token' && u.subject === 'local:admin');
            const sso = u.subject.startsWith('oidc:');
            return (
              <TableRow key={u.id}>
                <TableCell>{u.name}{u.email ? ` (${u.email})` : ''}</TableCell>
                <TableCell>{sso ? 'single sign-on' : 'API tokens'}</TableCell>
                <TableCell>
                  {sso ? (
                    <Tooltip title="Set by the identity provider at each sign-in"><span>{u.role}</span></Tooltip>
                  ) : (
                    <Can action="admin" platform what="change a role"><TextField select size="small" value={u.role} disabled={self} variant="standard"
                      onChange={(e) => update(u, { role: e.target.value })}
                      slotProps={{
                        htmlInput: { 'aria-label': `Role of ${u.name}` }
                      }}>
                      {roles.map((r) => <MenuItem key={r} value={r}>{r}</MenuItem>)}
                    </TextField></Can>
                  )}
                </TableCell>
                <TableCell>{fmtDate(u.last_seen_at)}</TableCell>
                <TableCell>
                  <Can action="admin" platform what="enable or disable a user"><Switch size="small" checked={!u.disabled} disabled={self}
                    onChange={(e) => update(u, { disabled: !e.target.checked })}
                    slotProps={{
                      input: { 'aria-label': `Enable ${u.name}` }
                    }} /></Can>
                </TableCell>
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
      <Stack
        direction="row"
        useFlexGap
        spacing={1}
        sx={{
          flexWrap: "wrap",
          mt: 2
        }}>
        <TextField size="small" label="New user or service account" value={draft.name}
          onChange={(e) => setDraft({ ...draft, name: e.target.value })} />
        <TextField select size="small" label="Role" value={draft.role} sx={{ minWidth: 140 }}
          onChange={(e) => setDraft({ ...draft, role: e.target.value })}>
          {roles.map((r) => <MenuItem key={r} value={r}>{r}</MenuItem>)}
        </TextField>
        <Can action="admin" platform what="add a user"><Button variant="outlined" onClick={add} disabled={!draft.name.trim()}>Add user</Button></Can>
      </Stack>
    </>
  );
}

function Projects({ roles, canCreate, onError }) {
  const [confirm, confirmDialog] = useConfirm();
  const current = getProjectId();
  const [projects, setProjects] = useState([]);
  const [members, setMembers] = useState(null);
  const [candidates, setCandidates] = useState([]);
  const [draft, setDraft] = useState('');
  const [adding, setAdding] = useState({ user_id: '', role: 'developer' });

  const load = useCallback(async () => {
    try {
      const list = await apiService.listProjects();
      setProjects(list);
      const mine = list.find((p) => p.id === current);
      if (current !== DEFAULT_PROJECT && mine?.role === 'admin') {
        const [m, c] = await Promise.all([
          apiService.listProjectMembers(current), apiService.listProjectCandidates(current),
        ]);
        setMembers(m);
        setCandidates(c);
      } else {
        setMembers(null);
      }
    } catch (err) {
      onError(errText(err));
    }
  }, [current, onError]);

  useEffect(() => {
    const first = setTimeout(load, 0);
    return () => clearTimeout(first);
  }, [load]);

  const act = (fn) => async () => {
    try {
      await fn();
      load();
    } catch (err) {
      onError(errText(err));
    }
  };
  const create = act(async () => {
    const project = await apiService.createProject({ name: draft.trim() });
    setDraft('');
    setProjectId(project.id);
    window.location.reload();
  });
  const currentName = projects.find((p) => p.id === current)?.name || current;
  const outsiders = candidates.filter((c) => !members?.some((m) => m.user_id === c.id));

  return (
    <Paper sx={{ p: 2, mb: 3 }}>
      {confirmDialog}
      <Typography variant="h6" gutterBottom>Projects</Typography>
      <Typography
        variant="body2"
        sx={{
          color: "text.secondary",
          mb: 2
        }}>
        Runs, model graphs and datasets belong to a project; choose it in the menu. In Default everyone has their
        platform role; in other projects only members, with their project role.
      </Typography>
      <Table size="small" sx={{ mb: 2 }}>
        <TableHead>
          <TableRow><TableCell>Project</TableCell><TableCell>Your role</TableCell><TableCell /></TableRow>
        </TableHead>
        <TableBody>
          {projects.map((p) => (
            <TableRow key={p.id} selected={p.id === current}>
              <TableCell>{p.name}</TableCell>
              <TableCell>{p.role}</TableCell>
              <TableCell align="right">
                {p.id === current ? <Chip size="small" label="current" /> : (
                  <Button size="small" onClick={() => { setProjectId(p.id); window.location.reload(); }}>Open</Button>
                )}
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      {canCreate && (
        <Stack
          direction="row"
          useFlexGap
          spacing={1}
          sx={{
            flexWrap: "wrap",
            mb: members ? 3 : 0
          }}>
          <TextField size="small" label="New project" value={draft} onChange={(e) => setDraft(e.target.value)} />
          <Can action="write" platform what="create a project"><Button variant="outlined" onClick={create} disabled={!draft.trim()}>Create</Button></Can>
        </Stack>
      )}
      {members && (
        <>
          <Stack
            direction="row"
            useFlexGap
            sx={{
              flexWrap: "wrap",
              alignItems: "center",
              mb: 1
            }}>
            <Typography variant="subtitle1" sx={{ flex: 1 }}>Members of {currentName}</Typography>
            <Can action="admin" what="delete a project"><Button size="small" color="error"
              onClick={act(async () => {
                const ok = await confirm({
                  title: `Delete ${currentName}?`, message: 'Only an empty project can be deleted.', confirmLabel: 'Delete', destructive: true,
                });
                if (!ok) return;
                await apiService.deleteProject(current);
                setProjectId(DEFAULT_PROJECT);
                window.location.reload();
              })}>
              Delete project
            </Button></Can>
          </Stack>
          <Table size="small">
            <TableBody>
              {members.map((m) => (
                <TableRow key={m.user_id}>
                  <TableCell>{m.name}{m.email ? ` (${m.email})` : ''}</TableCell>
                  <TableCell>
                    <Can action="admin" what="change a project role"><TextField select size="small" variant="standard" value={m.role}
                      onChange={(e) => act(() => apiService.setProjectMember(current, m.user_id, e.target.value))()}
                      slotProps={{
                        htmlInput: { 'aria-label': `Project role of ${m.name}` }
                      }}>
                      {roles.map((r) => <MenuItem key={r} value={r}>{r}</MenuItem>)}
                    </TextField></Can>
                  </TableCell>
                  <TableCell align="right">
                    <Can action="admin" what="remove a project member"><Tooltip title="Remove from project">
                      <IconButton size="small" aria-label={`Remove ${m.name}`}
                        onClick={act(async () => {
                          const ok = await confirm({
                            title: `Remove ${m.name} from ${currentName}?`,
                            message: 'They lose access to its runs, models and data. You can add them again later.',
                            confirmLabel: 'Remove', destructive: true,
                          });
                          if (ok) await apiService.removeProjectMember(current, m.user_id);
                        })}>
                        <DeleteOutlineOutlined fontSize="small" />
                      </IconButton>
                    </Tooltip></Can>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          <Stack
            direction="row"
            useFlexGap
            spacing={1}
            sx={{
              flexWrap: "wrap",
              mt: 2
            }}>
            <TextField select size="small" label="Add user" value={adding.user_id} sx={{ minWidth: 200 }}
              onChange={(e) => setAdding({ ...adding, user_id: e.target.value })}>
              {outsiders.map((c) => <MenuItem key={c.id} value={c.id}>{c.name}</MenuItem>)}
            </TextField>
            <TextField select size="small" label="Role" value={adding.role} sx={{ minWidth: 140 }}
              onChange={(e) => setAdding({ ...adding, role: e.target.value })}>
              {roles.map((r) => <MenuItem key={r} value={r}>{r}</MenuItem>)}
            </TextField>
            <Can action="admin" what="add a project member"><Button variant="outlined" disabled={!adding.user_id}
              onClick={act(async () => {
                await apiService.setProjectMember(current, adding.user_id, adding.role);
                setAdding({ user_id: '', role: 'developer' });
              })}>Add</Button></Can>
          </Stack>
        </>
      )}
    </Paper>
  );
}

export default function Access() {
  const [config, setConfig] = useState(null);
  const [me, setMe] = useState(null);
  const [tokens, setTokens] = useState([]);
  const [users, setUsers] = useState(null);
  const [showAll, setShowAll] = useState(false);
  const [creating, setCreating] = useState(false);
  const [created, setCreated] = useState(null);
  const [message, setMessage] = useState(null);

  const refresh = useCallback(async () => {
    try {
      const [cfg, who] = await Promise.all([apiService.getAuthConfig(), apiService.getMe()]);
      setConfig(cfg);
      setMe(who);
      const admin = who.role === 'admin';
      setUsers(admin ? await apiService.listUsers() : null);
      setTokens(await apiService.listApiTokens(admin && showAll));
    } catch (err) {
      setMessage({ severity: 'error', text: `Could not load access settings: ${errText(err)}` });
    }
  }, [showAll]);

  useEffect(() => {
    const first = setTimeout(refresh, 0);
    return () => clearTimeout(first);
  }, [refresh]);

  const showError = useCallback((text) => setMessage({ severity: 'error', text }), []);

  const revoke = async (token) => {
    try {
      await apiService.revokeApiToken(token.id);
      refresh();
    } catch (err) {
      setMessage({ severity: 'error', text: errText(err) });
    }
  };

  const signOut = () => signOutUser(me, config);

  if (!me || !config) {
    return <Box sx={{ p: 3 }}>{message ? <Alert severity={message.severity}>{message.text}</Alert> : 'Loading…'}</Box>;
  }
  // Roles and what they allow come from the backend (GET /auth/config).
  const roles = (config.roles || []).map((r) => r.id);
  const roleHelp = Object.fromEntries((config.roles || []).map((r) => [r.id, r.description]));
  const isAdmin = me.role === 'admin';

  return (
    <Box sx={{ p: 3, maxWidth: 1100 }}>
      <Typography variant="h5" gutterBottom>Access</Typography>
      {message && <Alert severity={message.severity} onClose={() => setMessage(null)} sx={{ mb: 2 }}>{message.text}</Alert>}
      {!config.auth_enabled && (
        <Alert severity="warning" sx={{ mb: 2 }}>
          Authentication is off: anyone who can reach the API acts as an admin. Set API_TOKENS or OIDC_ISSUER in
          backend/.env to turn it on; tokens made here start working then.
        </Alert>
      )}

      <Paper sx={{ p: 2, mb: 3 }}>
        <Stack
          direction="row"
          useFlexGap
          spacing={2}
          sx={{
            flexWrap: "wrap",
            alignItems: "center"
          }}>
          <Box sx={{ flex: 1 }}>
            <Typography variant="subtitle1">{me.name}{me.email ? ` (${me.email})` : ''}</Typography>
            <Typography variant="body2" sx={{
              color: "text.secondary"
            }}>
              Role <b>{me.role}</b> ({roleHelp[me.role] || ''}), signed in with {{
                oidc: 'single sign-on', token: 'an API token', 'env-token': 'the bootstrap token (API_TOKENS)', anonymous: 'no sign-in',
              }[me.via] || me.via}
            </Typography>
          </Box>
          {config.auth_enabled && <Button startIcon={<Logout />} onClick={signOut}>Sign out</Button>}
        </Stack>
      </Paper>

      <Paper sx={{ p: 2, mb: 3 }}>
        <Stack
          direction="row"
          useFlexGap
          sx={{
            flexWrap: "wrap",
            alignItems: "center",
            mb: 1
          }}>
          <Typography variant="h6" sx={{ flex: 1 }}>API tokens</Typography>
          {isAdmin && (
            <FormControlLabel control={<Switch checked={showAll} onChange={(e) => setShowAll(e.target.checked)} />}
              label="Everyone's" />
          )}
          <Button variant="contained" onClick={() => setCreating(true)}>New token</Button>
        </Stack>
        <Typography
          variant="body2"
          sx={{
            color: "text.secondary",
            mb: 2
          }}>
          For scripts, CI and the SDK: send <code>Authorization: Bearer &lt;token&gt;</code>. Only a hash is stored,
          so a token is shown once.
        </Typography>
        <TokenTable tokens={tokens} users={showAll ? users : null} onRevoke={revoke} />
      </Paper>

      <Projects roles={roles} canCreate={me.role !== 'viewer'} onError={showError} />

      {isAdmin && users && (
        <Paper sx={{ p: 2 }}>
          <Typography variant="h6" gutterBottom>Users</Typography>
          <Users users={users} roles={roles} me={me} onChange={refresh} onError={showError} />
        </Paper>
      )}

      <NewTokenDialog open={creating} roles={roles} roleHelp={roleHelp} maxRole={me.role} users={isAdmin ? users : null}
        onClose={() => setCreating(false)}
        onCreated={(token) => { setCreating(false); setCreated(token); refresh(); }} />

      <NewTokenShown token={created} onClose={() => setCreated(null)} />
    </Box>
  );
}
