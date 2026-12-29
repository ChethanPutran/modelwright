// Steps running or waiting in every project: the pool and compute unit of each (D23), why it waits, and its memory.
import { Link, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import { StatusDot, compactTableSx, statusLabel } from '../../components/ui';
import { machineOfUnit, machinePath } from './machineModel';

// Presentation only: the tone of a queue state.
const TONE = { running: 'running', waiting_for_memory: 'paused', queued: 'queued', paused: 'paused' };

export default function QueueTable({ queue }) {
  if (!queue.length) {
    return (
      <Typography
        variant="body2"
        sx={{
          color: "text.secondary",
          px: 2,
          pb: 1.5
        }}>Nothing is running or waiting.</Typography>
    );
  }
  return (
    <Table size="small" aria-label="Job queue" sx={compactTableSx}>
      <TableHead>
        <TableRow>
          <TableCell>Job</TableCell>
          <TableCell>Project</TableCell>
          <TableCell>State</TableCell>
          <TableCell>Pool</TableCell>
          <TableCell>Runs on</TableCell>
          <TableCell align="right">Reserved</TableCell>
        </TableRow>
      </TableHead>
      <TableBody>
        {queue.map((q) => (
          <TableRow key={q.job_id}>
            <TableCell>{q.label}</TableCell>
            <TableCell>{q.project_name}</TableCell>
            <TableCell>
              <StatusDot status={TONE[q.state] || q.state} label={statusLabel(q.state)} variant="inline" />
              {q.waiting_reason && <Typography component="span" sx={{ display: 'block', fontSize: 12, color: 'text.secondary' }}>{q.waiting_reason}</Typography>}
            </TableCell>
            <TableCell>{q.pool || '—'}</TableCell>
            <TableCell>
              {q.unit_id || q.machine_id ? (
                <Link component={RouterLink} to={machinePath(q.machine_id || machineOfUnit(q.unit_id))} underline="hover" color="inherit">
                  {q.unit_id || q.machine_id}
                </Link>
              ) : '—'}
            </TableCell>
            <TableCell align="right" sx={{ fontVariantNumeric: 'tabular-nums' }}>
              {`${Number(q.reserved_memory_gb).toLocaleString(undefined, { maximumFractionDigits: 1 })} GB`}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}
