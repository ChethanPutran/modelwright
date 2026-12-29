// A machine's workers (D28 M4): its planned compute units with what its agent reports, then plain workers and ones that
// stopped reporting (stale). Units of a node take the unit actions; other workers have none. A worker whose log its
// machine can read has a Log button (`log`, D28 phase 3).
import { Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { ArticleOutlined, PauseCircleOutlineOutlined, PlayArrow, RestartAlt, StopCircleOutlined } from '@mui/icons-material';
import { StatusDot, compactTableSx } from '../../../components/ui';
import ActionButton from '../../../components/ui/ActionButton.jsx';
import Can from '../../../components/ui/Can.jsx';
import { formatAgo } from '../../../utils/format';
import { UNIT_LABEL, UNIT_TONE, usesText, workerDetail } from '../machineModel';

const BUTTONS = {
  restart: [RestartAlt, 'Restart', 'Restart'],
  drain: [PauseCircleOutlineOutlined, 'Drain: finish the step, then stop', 'Drain'],
  start: [PlayArrow, 'Start', 'Start'],
  stop_now: [StopCircleOutlined, 'Stop now: its step is queued again', 'Stop now'],
};

export default function WorkersTable({ workers, onAction, onLog }) {
  if (!workers.length) {
    return <Typography variant="body2" sx={{ color: 'text.secondary', pb: 1 }}>No worker of this machine has reported.</Typography>;
  }
  return (
    <Table size="small" aria-label="Workers" sx={compactTableSx}>
      <TableHead>
        <TableRow>
          <TableCell>Worker</TableCell>
          <TableCell>Uses</TableCell>
          <TableCell>State</TableCell>
          <TableCell align="right">Steps</TableCell>
          <TableCell>Last heartbeat</TableCell>
          <TableCell sx={{ width: 150 }} />
        </TableRow>
      </TableHead>
      <TableBody>
        {workers.map((w) => {
          const detail = workerDetail(w);
          return (
            <TableRow key={w.worker_id} sx={w.stale ? { '& td': { color: 'text.secondary' } } : undefined}>
              <TableCell sx={{ fontWeight: 600 }}>{w.unit || w.worker_id}</TableCell>
              <TableCell>{usesText(w)}</TableCell>
              <TableCell>
                <StatusDot status={UNIT_TONE[w.state] || w.state} label={UNIT_LABEL[w.state] || w.state} variant="inline" />
                {detail && <Typography component="span" sx={{ display: 'block', fontSize: 12, color: 'text.secondary' }}>{detail}</Typography>}
              </TableCell>
              <TableCell align="right">{w.active_steps}</TableCell>
              <TableCell>{w.last_seen_at ? formatAgo(w.last_seen_at) : '—'}</TableCell>
              <TableCell sx={{ whiteSpace: 'nowrap' }}>
                {w.log && w.unit && (
                  <ActionButton icon={ArticleOutlined} label="Log: its last lines" aria-label={`Log of ${w.unit}`} sx={{ mr: 0.5 }} onClick={() => onLog(w)} />
                )}
                {w.actions.length > 0 && (
                  <Can action="write" platform what="control a worker">
                    {w.actions.map((action) => {
                      const [icon, label, verb] = BUTTONS[action];
                      return (
                        <ActionButton key={action} icon={icon} label={label} aria-label={`${verb} ${w.unit}`} sx={{ mr: 0.5 }}
                          color={action === 'stop_now' ? 'error' : undefined} onClick={() => onAction(w, action)} />
                      );
                    })}
                  </Can>
                )}
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}
