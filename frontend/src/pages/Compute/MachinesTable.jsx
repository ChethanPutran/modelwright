// The machines that run steps: hardware, heartbeat state (and, with shared workers, whether registered) and live
// CPU / RAM / GPU / VRAM use.
import { Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { StatusDot, compactTableSx } from '../../components/ui';
import UsageMeter from '../../components/ui/UsageMeter';
import { formatAgo } from '../../utils/format';
import { DeleteOutlineOutlined, DriveFileRenameOutline } from '@mui/icons-material';
import ActionButton from '../../components/ui/ActionButton.jsx';
import Can from '../../components/ui/Can.jsx';

const METERS = [['cpu_percent', 'CPU'], ['memory_percent', 'RAM'], ['gpu_percent', 'GPU'], ['vram_percent', 'VRAM']];
// Presentation only: the tone of a machine state.
const TONE = { online: 'healthy', lost: 'failed' };

const gb = (v) => `${Number(v).toLocaleString(undefined, { maximumFractionDigits: 1 })} GB`;

/** "4× A100 80GB 80 GB · 64 CPU · 512 GB", or "CPU only · 8 CPU · 16 GB". */
function hardwareText(hw) {
  const groups = {};
  (hw?.gpus || []).forEach((g) => {
    // Many GPU names already carry their memory ("A100 80GB").
    const key = /\d\s*GB/i.test(g.name) ? g.name : `${g.name} ${gb(g.memory_gb)}`;
    groups[key] = (groups[key] || 0) + 1;
  });
  const parts = Object.entries(groups).map(([name, n]) => `${n}× ${name}`);
  if (!parts.length) parts.push('CPU only');
  if (hw?.cpu_count) parts.push(`${hw.cpu_count} CPU`);
  if (hw?.memory_gb) parts.push(gb(hw.memory_gb));
  return parts.join(' · ');
}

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
            <TableCell sx={{ fontWeight: 600 }}>{m.name}</TableCell>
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
