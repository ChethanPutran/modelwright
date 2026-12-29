// API tokens: the table, the "New token" dialog and the dialog that shows a new token once. Used by Access and Team.
import { useState } from 'react';
import {
  Alert, Box, Button, Chip, Dialog, DialogActions, DialogContent, DialogTitle, IconButton, Link, MenuItem, Stack, Table,
  TableBody, TableCell, TableHead, TableRow, TextField, Tooltip, Typography,
} from '@mui/material';
import { ContentCopy, DeleteOutlineOutlined } from '@mui/icons-material';
import { apiService } from '../../services/api';
import { errorText as errText } from '../../utils/plannedAction';
import { formatLastSeen, formatShortDate, formatTime } from '../../utils/format';
import useConfirm from '../../components/ui/useConfirm';
import { compactTableSx } from '../../components/ui/compactStyles';
import { MONO_STACK } from '../../components/Theme';

const fmtDate = (iso) => formatTime(iso) || '—';
const STATE_COLOR = { active: 'success', expired: 'warning', revoked: 'default' };

// The Team screen's short form: name and prefix, role, created, last used and a Revoke link.
function CompactTokenTable({ tokens, onRevoke }) {
  return (
    <Table size="small" sx={compactTableSx} aria-label="API tokens">
      <TableHead>
        <TableRow>
          <TableCell>Name</TableCell>
          <TableCell>Role</TableCell>
          <TableCell>Created</TableCell>
          <TableCell>Last used</TableCell>
          <TableCell />
        </TableRow>
      </TableHead>
      <TableBody>
        {tokens.map((t) => (
          <TableRow key={t.id}>
            <TableCell>
              <Box component="span" sx={{ fontWeight: 600 }}>{t.name}</Box>{' '}
              <Typography component="span" sx={{ fontFamily: MONO_STACK, fontSize: 11, lineHeight: '1.55 !important', color: 'text.secondary' }}>{`${t.prefix}…`}</Typography>
            </TableCell>
            <TableCell>{t.role}</TableCell>
            <TableCell sx={{ color: 'text.secondary', fontSize: '11px !important' }}>{formatShortDate(t.created_at)}</TableCell>
            <TableCell sx={{ color: 'text.secondary', fontSize: '11px !important' }}>{formatLastSeen(t.last_used_at) || 'never'}</TableCell>
            <TableCell>
              {t.state === 'active' ? (
                <Link component="button" underline="none" color="error" sx={{ fontSize: 12 }} onClick={() => onRevoke(t)}>Revoke</Link>
              ) : t.state}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

/** The tokens and a Revoke action that asks first; `onRevoke(token)` runs once the user agreed. */
export function TokenTable({ tokens, users, onRevoke, compact = false }) {
  const [confirm, confirmDialog] = useConfirm();
  const revoke = async (token) => {
    const ok = await confirm({
      title: `Revoke ${token.name}?`,
      message: 'Scripts and services that use this token stop working at once. A revoked token cannot be turned on again.',
      confirmLabel: 'Revoke', destructive: true,
    });
    if (ok) onRevoke(token);
  };
  if (!tokens.length) return (
    <Typography sx={{
      color: "text.secondary"
    }}>No tokens yet.</Typography>
  );
  const Rows = compact ? CompactTokenTable : FullTokenTable;
  return <>{confirmDialog}<Rows tokens={tokens} users={users} onRevoke={revoke} /></>;
}

function FullTokenTable({ tokens, users, onRevoke }) {
  const owner = (id) => users?.find((u) => u.id === id)?.name;
  return (
    <Table size="small">
      <TableHead>
        <TableRow>
          <TableCell>Name</TableCell>
          {users && <TableCell>Owner</TableCell>}
          <TableCell>Starts with</TableCell>
          <TableCell>Role</TableCell>
          <TableCell>State</TableCell>
          <TableCell>Expires</TableCell>
          <TableCell>Last used</TableCell>
          <TableCell />
        </TableRow>
      </TableHead>
      <TableBody>
        {tokens.map((t) => (
          <TableRow key={t.id}>
            <TableCell>{t.name}</TableCell>
            {users && <TableCell>{owner(t.user_id) || t.user_id}</TableCell>}
            <TableCell sx={{ fontFamily: 'monospace' }}>{t.prefix}…</TableCell>
            <TableCell>{t.role}</TableCell>
            <TableCell><Chip size="small" label={t.state} color={STATE_COLOR[t.state]} /></TableCell>
            <TableCell>{t.expires_at ? fmtDate(t.expires_at) : 'never'}</TableCell>
            <TableCell>{fmtDate(t.last_used_at)}</TableCell>
            <TableCell align="right">
              {t.state === 'active' && (
                <Tooltip title="Revoke">
                  <IconButton size="small" aria-label={`Revoke ${t.name}`} onClick={() => onRevoke(t)}>
                    <DeleteOutlineOutlined fontSize="small" />
                  </IconButton>
                </Tooltip>
              )}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

export function NewTokenDialog({ open, roles, roleHelp, maxRole, users, onClose, onCreated }) {
  const allowed = roles.slice(0, roles.indexOf(maxRole) + 1);
  const [form, setForm] = useState({ name: '', role: '', expires_days: 90, user_id: '' });
  const [error, setError] = useState(null);
  const submit = async () => {
    try {
      const created = await apiService.createApiToken({
        name: form.name.trim(),
        role: form.role || null,
        expires_days: form.expires_days === '' ? null : Number(form.expires_days),
        user_id: form.user_id || null,
      });
      setForm({ name: '', role: '', expires_days: 90, user_id: '' });
      setError(null);
      onCreated(created);
    } catch (err) {
      setError(errText(err));
    }
  };
  return (
    <Dialog open={open} onClose={onClose} maxWidth="xs" fullWidth>
      <DialogTitle>New API token</DialogTitle>
      <DialogContent>
        <Stack spacing={2} sx={{ mt: 1 }}>
          {error && <Alert severity="error">{error}</Alert>}
          <TextField label="Name" value={form.name} autoFocus
            onChange={(e) => setForm({ ...form, name: e.target.value })} helperText="Where it is used, e.g. laptop or CI" />
          {users && (
            <TextField select label="For user" value={form.user_id}
              onChange={(e) => setForm({ ...form, user_id: e.target.value })} helperText="Empty: yourself">
              <MenuItem value="">Myself</MenuItem>
              {users.filter((u) => !u.disabled).map((u) => <MenuItem key={u.id} value={u.id}>{u.name} ({u.role})</MenuItem>)}
            </TextField>
          )}
          <TextField select label="Role" value={form.role}
            onChange={(e) => setForm({ ...form, role: e.target.value })} helperText="At most the owner's role">
            <MenuItem value="">Same as the owner</MenuItem>
            {(users ? roles : allowed).map((r) => <MenuItem key={r} value={r}>{r}: {roleHelp[r] || ''}</MenuItem>)}
          </TextField>
          <TextField label="Expires after (days)" type="number" value={form.expires_days}
            onChange={(e) => setForm({ ...form, expires_days: e.target.value })} helperText="Empty: never" />
        </Stack>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Cancel</Button>
        <Button variant="contained" onClick={submit} disabled={!form.name.trim()}>Create</Button>
      </DialogActions>
    </Dialog>
  );
}

export function NewTokenShown({ token, onClose }) {
  return (
    <Dialog open={Boolean(token)} onClose={onClose} maxWidth="sm" fullWidth>
      <DialogTitle>Copy your new token</DialogTitle>
      <DialogContent>
        <Alert severity="info" sx={{ mb: 2 }}>It is shown only now. Store it somewhere safe.</Alert>
        <Stack direction="row" spacing={1} sx={{
          alignItems: "center"
        }}>
          <TextField fullWidth value={token?.token || ''} sx={{ fontFamily: 'monospace' }}
            slotProps={{
              htmlInput: { readOnly: true, 'aria-label': 'New token' }
            }} />
          <Tooltip title="Copy">
            <IconButton aria-label="Copy token" onClick={() => navigator.clipboard?.writeText(token?.token || '')}>
              <ContentCopy />
            </IconButton>
          </Tooltip>
        </Stack>
      </DialogContent>
      <DialogActions><Button onClick={onClose}>Done</Button></DialogActions>
    </Dialog>
  );
}
