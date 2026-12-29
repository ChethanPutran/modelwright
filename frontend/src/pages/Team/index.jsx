// Team and access (d21 "Team"): who you are, who is in the open project, and API tokens; for a platform admin also the
// workspace's members and roles, pending invites and everyone's tokens. What each role allows comes from GET /auth/config.
import React, { useState } from 'react';
import { Alert, Box, Button, LinearProgress, Typography } from '@mui/material';
import { PageHeading, Panel, StatusDot, designPageSx, smallButtonSx, useConfirm } from '../../components/ui';
import WorkspaceSettingsPane from '../../components/WorkspaceSettingsPane';
import { apiService } from '../../services/api';
import { useApiData } from '../../hooks/useApiData';
import { runAction } from '../../utils/plannedAction';
import { formatSentDay } from '../../utils/format';
import { NewTokenDialog, NewTokenShown, TokenTable } from './tokens';
import { cancelInvite, inviteText, loadTeam, resendInvite, sendInvite } from './api';
import AddAccountDialog from './AddAccountDialog';
import InviteDialog from './InviteDialog';
import MembersTable from './MembersTable';
import ProjectMembers from './ProjectMembers';
import { roleLabel } from './roles';
import Can from '../../components/ui/Can.jsx';

const small = { minWidth: 0, minHeight: 24, height: 24, py: 0, px: 1, fontSize: 12 };
const SIGNED_IN_WITH = {
  oidc: 'single sign-on', token: 'an API token', 'env-token': 'the bootstrap token (API_TOKENS)', anonymous: 'no sign-in',
};
const count = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

export default function Team() {
  const { data, error, loading, reload } = useApiData(loadTeam);
  const [message, setMessage] = useState(null);
  const [confirm, confirmDialog] = useConfirm();
  const [inviting, setInviting] = useState(false);
  const [adding, setAdding] = useState(false);
  const [creatingToken, setCreatingToken] = useState(false);
  const [createdToken, setCreatedToken] = useState(null);

  const act = async (action, doneText) => {
    const result = await runAction(action, doneText);
    setMessage(result);
    if (result.severity === 'success') reload();
    return result.severity === 'success';
  };

  if (loading) return <><WorkspaceSettingsPane active="team" /><LinearProgress /></>;
  if (error) return <><WorkspaceSettingsPane active="team" /><Alert severity="error">Could not load the team: {error}</Alert></>;

  const { config, me, users, tokens, invites } = data;
  const roles = config.roles || [];
  const pending = invites.filter((i) => i.status === 'pending');

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '12px', minWidth: 0, ...designPageSx(14, 18) }}>
      <WorkspaceSettingsPane active="team" />
      <PageHeading
        title="Team and access"
        subtitle={users ? `${count(users.length, 'member')} · ${count(pending.length, 'pending invite')}` : 'Your access and your project'}
      >
        <StatusDot
          status={config.oidc?.enabled ? 'healthy' : 'pending'}
          label={config.oidc?.enabled ? 'Single sign-on via OIDC · connected' : 'Single sign-on off'}
          sx={{ fontWeight: 400 }}
        />
        <Can action="admin" platform what="add an account"><Button variant="outlined" onClick={() => setAdding(true)}>Add Account…</Button></Can>
        <Can action="admin" platform what="invite people"><Button variant="contained" onClick={() => setInviting(true)}>Invite…</Button></Can>
      </PageHeading>

      {message && <Alert severity={message.severity} onClose={() => setMessage(null)}>{message.text}</Alert>}
      {!config.auth_enabled && (
        <Alert severity="warning">
          Authentication is off: anyone who can reach the API acts as an admin. Roles and tokens take effect once it is on.
        </Alert>
      )}

      <Panel variant="card" title="You">
        <Typography variant="body2">
          <b>{me.name}</b>{me.email ? ` (${me.email})` : ''}, {roleLabel(roles, me.role)} in this workspace, signed in with {SIGNED_IN_WITH[me.via] || me.via}.
        </Typography>
        <Box component="dl" sx={{ m: 0, display: 'grid', gridTemplateColumns: 'max-content minmax(0, 1fr)', columnGap: 2, rowGap: '4px', fontSize: 12 }}>
          {roles.map((r) => (
            <React.Fragment key={r.id}>
              <Box component="dt" sx={{ fontWeight: r.id === me.role ? 700 : 400 }}>{roleLabel(roles, r.id)}</Box>
              <Box component="dd" sx={{ m: 0, color: 'text.secondary' }}>{r.description}</Box>
            </React.Fragment>
          ))}
        </Box>
      </Panel>

      <ProjectMembers roles={roles} act={act} confirm={confirm} />

      {users && <Panel variant="card" title="Workspace members" sx={{ pb: '6px' }} bodySx={{ overflowX: 'auto' }}>
        <MembersTable
          users={users} roles={roles} me={me}
          onRole={(u, role) => act(() => apiService.updateUser(u.id, { role }), `${u.name} is now ${role}.`)}
          onDisable={(u) => act(() => apiService.updateUser(u.id, { disabled: !u.disabled }), u.disabled ? `${u.name} can sign in again.` : `${u.name} is disabled; their tokens stop working.`)}
          onDelete={async (u) => {
            const ok = await confirm({
              title: `Delete ${u.name}?`,
              message: 'Their project memberships and API tokens are removed. The audit log and run history keep their name. To keep the account but block sign-in, disable it instead.',
              confirmLabel: 'Delete', destructive: true,
            });
            if (ok) act(() => apiService.deleteUser(u.id), `${u.name} deleted.`);
          }}
        />
      </Panel>}

      {users && (
        <Panel variant="card" title="Pending invites">
          {pending.length === 0 && <Typography variant="body2" sx={{ color: 'text.secondary' }}>No pending invites.</Typography>}
          {pending.map((v) => (
            <Box key={v.id} sx={{ display: 'flex', alignItems: 'center', gap: 1, fontSize: 12 }}>
              <Box sx={{ display: 'flex', flexDirection: 'column', flexGrow: 1, minWidth: 0 }}>
                <Typography sx={{ fontSize: 12 }} noWrap>{v.email}</Typography>
                <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{roleLabel(roles, v.role)} · sent {formatSentDay(v.sent_at)}</Typography>
              </Box>
              <Button size="small" variant="outlined" sx={small} onClick={() => act(() => resendInvite(v.id), (r) => inviteText(`New invite link for ${v.email}`, r))}>Resend</Button>
              <Button size="small" variant="outlined" sx={{ ...small, color: 'error.main' }} onClick={() => act(() => cancelInvite(v.id), `Invite to ${v.email} cancelled.`)}>Cancel</Button>
            </Box>
          ))}
        </Panel>
      )}

      <Panel
        variant="card"
        title={users ? 'API tokens' : 'Your API tokens'}
        actions={<Button size="small" variant="outlined" sx={smallButtonSx} onClick={() => setCreatingToken(true)}>New Token…</Button>}
      >
        <Box sx={{ overflowX: 'auto' }}>
          <TokenTable tokens={tokens} users={users} roles={roles} onRevoke={(t) => act(() => apiService.revokeApiToken(t.id), `${t.name} revoked.`)} />
        </Box>
        <Typography variant="caption" component="div" sx={{ color: 'text.secondary' }}>
          For scripts, CI and the SDK: send <code>Authorization: Bearer &lt;token&gt;</code>. A token is shown once, when it is created; only its hash is stored.
        </Typography>
      </Panel>

      <InviteDialog
        open={inviting} roles={roles} onClose={() => setInviting(false)}
        onSend={(body) => { setInviting(false); act(() => sendInvite(body), (r) => inviteText(`Invite created for ${body.email}`, r)); }}
      />
      <AddAccountDialog
        open={adding} roles={roles} onClose={() => setAdding(false)}
        onAdd={(body) => { setAdding(false); act(() => apiService.createUser(body), `${body.name} added. Make an API token for it to sign in.`); }}
      />
      <NewTokenDialog
        open={creatingToken} roles={roles.map((r) => r.id)} roleHelp={Object.fromEntries(roles.map((r) => [r.id, r.description]))}
        maxRole={me.role} users={users} onClose={() => setCreatingToken(false)}
        onCreated={(token) => { setCreatingToken(false); setCreatedToken(token); reload(); }}
      />
      <NewTokenShown token={createdToken} onClose={() => setCreatedToken(null)} />
      {confirmDialog}
    </Box>
  );
}
