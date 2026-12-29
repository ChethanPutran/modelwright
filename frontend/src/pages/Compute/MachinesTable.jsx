// The machines that run steps: hardware, heartbeat state (and, with shared workers, whether registered) and live
// CPU / RAM / GPU / VRAM use.
import { Link, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import { StatusDot, compactTableSx } from '../../components/ui';
import UsageMeter from '../../components/ui/UsageMeter';
import { formatAgo } from '../../utils/format';
import { DeleteOutlineOutlined, DriveFileRenameOutline } from '@mui/icons-material';
import ActionButton from '../../components/ui/ActionButton.jsx';
import Can from '../../components/ui/Can.jsx';
import { hardwareText, machinePath } from './machineModel';

const METERS = [['cpu_percent', 'CPU'], ['memory_percent', 'RAM'], ['gpu_percent', 'GPU'], ['vram_percent', 'VRAM']];
// Presentation only: the tone of a machine state.
const TONE = { online: 'healthy', lost: 'failed' };

export default function MachinesTable({ machines, onRename, onRemove }) {
  if (!machines.length) {
    return (
      <Typography
        variant="body2"
        sx={{
          color: "text.secondary",
          px: 2,
          pb: 1.5
        }}>No machines have reported yet.</Typography>
    );
  }
  return (
    <Table size="small" aria-label="Machines" sx={compactTableSx}>
      <TableHead>
        <TableRow>
          <TableCell>Machine</TableCell>
          <TableCell>Hardware</TableCell>
          <TableCell>Status</TableCell>
          {METERS.map(([key, label]) => <TableCell key={key} sx={{ width: '13%' }}>{label}</TableCell>)}
          <TableCell sx={{ width: 84 }} />
        </TableRow>
      </TableHead>
      <TableBody>
        {machines.map((m) => (
          <TableRow key={m.id}>
            <TableCell sx={{ fontWeight: 600 }}>
              <Link component={RouterLink} to={machinePath(m.id)} underline="hover" color="inherit">{m.name}</Link>
            </TableCell>
            <TableCell sx={{ color: 'text.secondary', fontSize: '11px !important' }}>{hardwareText(m.hardware)}</TableCell>
            <TableCell>
              <StatusDot
                status={TONE[m.status] || m.status}
                label={m.status === 'lost' ? `Lost · last heartbeat ${formatAgo(m.last_heartbeat_at)}` : 'Online'}
                variant="inline" sx={{ color: m.status === 'lost' ? 'error.main' : 'success.main' }}
              />
              {m.local && (
                <Typography component="span" sx={{ display: 'block', fontSize: 11, color: 'text.secondary' }}>this server</Typography>
              )}
              {m.registered === false && (
                <Typography component="span" sx={{ display: 'block', fontSize: 11, color: 'warning.main' }}>not registered</Typography>
              )}
            </TableCell>
            {METERS.map(([key, label]) => {
              const v = m.usage ? m.usage[key] : null;
              return (
                <TableCell key={key}>
                  <UsageMeter percent={v} labelWidth={30} trackColor="background.track" tip={`${label} ${v === null || v === undefined ? 'not available' : `${Math.round(v)}%`}`} />
                </TableCell>
              );
            })}
            <TableCell sx={{ whiteSpace: 'nowrap' }}>
              {m.editable && <Can action="write" platform what="rename a machine"><ActionButton icon={DriveFileRenameOutline} label="Rename…" aria-label={`Rename ${m.name}`} sx={{ mr: 0.5 }} onClick={() => onRename(m)} /></Can>}
              {m.removable && <Can action="write" platform what="remove a machine"><ActionButton icon={DeleteOutlineOutlined} label="Remove…" color="error" aria-label={`Remove ${m.name}`} onClick={() => onRemove(m)} /></Can>}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}
