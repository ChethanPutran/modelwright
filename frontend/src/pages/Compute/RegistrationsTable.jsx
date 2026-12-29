// Machine registrations (GET /compute/machines/registrations): every join token, newest first, with the machine that
// redeemed it; Revoke… withdraws a pending token or an active machine's registration.
import { Button, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { StatusDot, compactTableSx, smallButtonSx, statusLabel } from '../../components/ui';
import { formatTime } from '../../utils/format';
import Can from '../../components/ui/Can.jsx';

// Presentation only: the tone of a registration state.
const TONE = { pending: 'queued', active: 'healthy', expired: 'cancelled', revoked: 'failed' };
const REVOCABLE = new Set(['pending', 'active']);

export default function RegistrationsTable({ registrations, onRevoke }) {
  if (!registrations.length) {
    return (
      <Typography
        variant="body2"
        sx={{
          color: "text.secondary",
          px: 2,
          pb: 1.5
        }}>No join tokens yet. Register Machine… creates one.</Typography>
    );
  }
  return (
    <Table size="small" aria-label="Machine registrations" sx={compactTableSx}>
      <TableHead>
        <TableRow>
          <TableCell>Machine</TableCell>
          <TableCell>State</TableCell>
          <TableCell>Created</TableCell>
          <TableCell>Expires</TableCell>
          <TableCell>Joined</TableCell>
          <TableCell align="right" />
        </TableRow>
      </TableHead>
      <TableBody>
        {registrations.map((r) => (
          <TableRow key={r.id}>
            <TableCell sx={{ fontWeight: r.machine_id ? 600 : 400, color: r.machine_id ? 'text.primary' : 'text.secondary' }}>
              {r.machine_id || 'not joined yet'}
            </TableCell>
            <TableCell><StatusDot status={TONE[r.state] || r.state} label={statusLabel(r.state)} variant="inline" /></TableCell>
            <TableCell>{`${formatTime(r.created_at)} · ${r.created_by_id}`}</TableCell>
            <TableCell>{r.state === 'pending' ? formatTime(r.expires_at) : '—'}</TableCell>
            <TableCell>{r.used_at ? formatTime(r.used_at) : '—'}</TableCell>
            <TableCell align="right">
              {REVOCABLE.has(r.state) && (
                <Can action="write" platform what="revoke a machine"><Button size="small" variant="outlined" sx={{ ...smallButtonSx, color: 'error.main' }}
                        aria-label={`Revoke ${r.machine_id || r.id}`} onClick={() => onRevoke(r)}>
                  Revoke…
                </Button></Can>
              )}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}
