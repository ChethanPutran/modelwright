// Workspace members: who, role (editable, except for yourself and single sign-on users), GPU hours this month against
// the quota, and last activity. GPU hours are shown once GET /auth/users reports them (d21 TeamMember).
import { Box, Button, MenuItem, Table, TableBody, TableCell, TableHead, TableRow, TextField, Tooltip, Typography } from '@mui/material';
import InitialsAvatar from '../../components/ui/InitialsAvatar';
import UsageMeter from '../../components/ui/UsageMeter';
import SelectCaret from '../../components/ui/SelectCaret';
import { compactTableSx } from '../../components/ui/compactStyles';
import { formatLastSeen } from '../../utils/format';
import { roleLabel } from './roles';
import Can from '../../components/ui/Can.jsx';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined } from '@mui/icons-material';


function GpuHours({ user }) {
  const used = user.gpu_hours_month;
  const quota = user.gpu_quota_hours;
  if (used === undefined || used === null) {
    return (
      <Typography variant="caption" sx={{
        color: "text.secondary"
      }}>not reported yet</Typography>
    );
  }
  if (!quota) return <UsageMeter percent={0} label="no quota" labelWidth={64} tip={`${used} GPU hours, no quota`} />;
  return (
    <UsageMeter percent={(100 * used) / quota} label={`${used} / ${quota} h`} labelWidth={64} tip={`${used} of ${quota} GPU hours used`} />
  );
}

const selectSx = {
  width: 110, // the design's .inp: 92 px content box, 8 px padding and a 1 px border (26 px tall inside)
  '& .MuiInputBase-root': { height: 28, fontSize: 12, borderRadius: '5px' },
  '& .MuiOutlinedInput-notchedOutline': { borderColor: 'line.frame' },
  '& .MuiSelect-select': { py: 0, pt: '1px', pl: '9px', pr: '20px !important' },
};

const actionSx = { minWidth: 0, minHeight: 24, height: 24, py: 0, px: 1, fontSize: 12 };

export default function MembersTable({ users, roles, me, onRole, onDisable, onDelete }) {
  return (
    <Table size="small" aria-label="Members" sx={compactTableSx}>
      <TableHead>
        <TableRow>
          <TableCell>Member</TableCell>
          <TableCell>Role</TableCell>
          <TableCell sx={{ width: '28%' }}>GPU hours this month</TableCell>
          <TableCell>Last active</TableCell>
          <TableCell />
        </TableRow>
      </TableHead>
      <TableBody>
        {users.map((u) => {
          // The bootstrap token (API_TOKENS) acts as the local:admin user.
          const self = u.id === me.user_id || (me.via === 'env-token' && u.subject === 'local:admin');
          const sso = String(u.subject || '').startsWith('oidc:');
          const locked = sso || self;
          const select = (
            <Can action="admin" platform what="change a role"><TextField
              select size="small" value={u.role} sx={selectSx}
              slotProps={{ htmlInput: { 'aria-label': `Role of ${u.name}` }, select: { readOnly: locked, IconComponent: SelectCaret } }}
              onChange={(e) => onRole(u, e.target.value)}
            >
              {roles.map((r) => <MenuItem key={r.id} value={r.id} sx={{ fontSize: 12 }}>{roleLabel(roles, r.id)}</MenuItem>)}
            </TextField></Can>
          );
          return (
            <TableRow key={u.id} sx={{ opacity: u.disabled ? 0.55 : 1 }}>
              <TableCell>
                <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                  <InitialsAvatar name={u.name} id={u.id} size={26} muted={u.disabled} twoLetters />
                  <Box sx={{ display: 'flex', flexDirection: 'column', minWidth: 0 }}>
                    <Typography sx={{ fontSize: 12, fontWeight: 600 }} noWrap>{u.name}{u.disabled ? ' (disabled)' : ''}</Typography>
                    <Typography sx={{ fontSize: 12, color: 'text.secondary' }} noWrap>
                      {u.email || (u.kind === 'service_account' ? 'service account' : 'no email · API tokens only')}
                    </Typography>
                  </Box>
                </Box>
              </TableCell>
              <TableCell>
                {locked ? (
                  <Tooltip title={sso ? 'Set by the identity provider at each sign-in' : 'You cannot change your own role'}>
                    <span>{select}</span>
                  </Tooltip>
                ) : select}
              </TableCell>
              <TableCell><GpuHours user={u} /></TableCell>
              <TableCell sx={{ color: 'text.secondary', fontSize: '12px !important' }}>{formatLastSeen(u.last_seen_at) || '—'}</TableCell>
              <TableCell align="right" sx={{ whiteSpace: 'nowrap' }}>
                {!self && onDisable && (
                  <Can action="admin" platform what="disable a user"><Button size="small" variant="outlined" sx={{ ...actionSx, mr: 0.5 }} aria-label={`${u.disabled ? 'Enable' : 'Disable'} ${u.name}`}
                    onClick={() => onDisable(u)}>{u.disabled ? 'Enable' : 'Disable'}</Button></Can>
                )}
                {!self && onDelete && (
                  <Can action="admin" platform what="delete a user"><ActionButton icon={DeleteOutlineOutlined} label="Delete…" color="error" aria-label={`Delete ${u.name}`}
                    onClick={() => onDelete(u)}/></Can>
                )}
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}
