// Team (d21 "Team"): workspace members and their roles, pending invites and API tokens. Members and tokens use the
// existing /auth routes (the same pieces as Access); invites are planned.
import { useState } from 'react';
import { Alert, Box, Button, LinearProgress, Typography } from '@mui/material';
import { PageHeading, Panel, StatusDot, designPageSx, smallButtonSx, useConfirm } from '../../components/ui';
import WorkspaceSettingsPane from '../../components/WorkspaceSettingsPane';
import { apiService } from '../../services/api';
import { useApiData } from '../../hooks/useApiData';
import { runAction } from '../../utils/plannedAction';
import { formatSentDay } from '../../utils/format';
import { NewTokenDialog, NewTokenShown, TokenTable } from '../Access/tokens';
import { cancelInvite, inviteText, loadTeam, resendInvite, sendInvite } from './api';
import InviteDialog from './InviteDialog';
import MembersTable from './MembersTable';
import { roleLabel } from './roles';
import Can from '../../components/ui/Can.jsx';

const small = { minWidth: 0, minHeight: 24, height: 24, py: 0, px: 1, fontSize: 12 };
const count = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

export default function Team() {
  const { data, error, loading, reload } = useApiData(loadTeam);
  const [message, setMessage] = useState(null);
  const [confirm, confirmDialog] = useConfirm();
  const [inviting, setInviting] = useState(false);
  const [creatingToken, setCreatingToken] = useState(false);
  const [createdToken, setCreatedToken] = useState(null);

  const act = async (action, doneText) => {
    const result = await runAction(action, doneText);
    setMessage(result);
    if (result.severity === 'success') reload();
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
        subtitle={`${count(users.length, 'member')} · ${count(pending.length, 'pending invite')}`}
      >
        <StatusDot
          status={config.oidc?.enabled ? 'healthy' : 'pending'}
          label={config.oidc?.enabled ? 'Single sign-on via OIDC · connected' : 'Single sign-on off'}
          sx={{ fontWeight: 400 }}
        />
        <Can action="admin" platform what="invite people"><Button variant="contained" onClick={() => setInviting(true)}>Invite…</Button></Can>
      </PageHeading>

      {message && <Alert severity={message.severity} onClose={() => setMessage(null)}>{message.text}</Alert>}
      {!config.auth_enabled && (
        <Alert severity="warning">
          Authentication is off: anyone who can reach the API acts as an admin. Roles and tokens take effect once it is on.
        </Alert>
      )}

      <Panel variant="card" title="Members" sx={{ pb: '6px' }}>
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
      </Panel>

      <Box sx={{ display: 'grid', gap: '12px', alignItems: 'start', gridTemplateColumns: { xs: '1fr', md: 'minmax(0, 0.8fr) minmax(0, 1.2fr)' } }}>
        <Panel variant="card" title="Pending invites" sx={{ alignSelf: 'stretch' }}>
          {pending.length === 0 && <Typography variant="body2" sx={{
            color: "text.secondary"
          }}>No pending invites.</Typography>}
          {pending.map((v) => (
            <Box key={v.id} sx={{ display: 'flex', alignItems: 'center', gap: 1, fontSize: 12 }}>
              <Box sx={{ display: 'flex', flexDirection: 'column', flexGrow: 1, minWidth: 0 }}>
                <Typography sx={{ fontSize: 12 }} noWrap>{v.email}</Typography>
                <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{roleLabel(roles, v.role)} · sent {formatSentDay(v.sent_at)}</Typography>
              </Box>
              <Can action="admin" platform what="resend an invite"><Button size="small" variant="outlined" sx={small} onClick={() => act(() => resendInvite(v.id), (r) => inviteText(`New invite link for ${v.email}`, r))}>Resend</Button></Can>
              <Can action="admin" platform what="cancel an invite"><Button size="small" variant="outlined" sx={{ ...small, color: 'error.main' }} onClick={() => act(() => cancelInvite(v.id), `Invite to ${v.email} cancelled.`)}>Cancel</Button></Can>
            </Box>
          ))}
          <Box sx={{ p: '9px 12px', borderRadius: 2, bgcolor: 'background.subtle', fontSize: 12, color: 'text.secondary', lineHeight: '1.45 !important' }}>
            Owners manage members and secrets. Editors run and deploy. Viewers read runs, models and reports.
          </Box>
        </Panel>

        <Panel
          variant="card"
          title="API tokens"
          actions={<Button size="small" variant="outlined" sx={smallButtonSx} onClick={() => setCreatingToken(true)}>New Token…</Button>}
          sx={{ pb: '6px' }}
        >
          <TokenTable compact tokens={tokens} users={users} onRevoke={(t) => act(() => apiService.revokeApiToken(t.id), `${t.name} revoked.`)} />
          <Typography variant="caption" component="div" sx={{
            color: "text.secondary"
          }}>
            A token is shown once, when it is created. Only its hash is stored.
          </Typography>
        </Panel>
      </Box>

      <InviteDialog
        open={inviting} roles={roles} onClose={() => setInviting(false)}
        onSend={(body) => { setInviting(false); act(() => sendInvite(body), (r) => inviteText(`Invite created for ${body.email}`, r)); }}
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
