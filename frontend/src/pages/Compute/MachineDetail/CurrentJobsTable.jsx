// The live steps on a machine (D28 M3): running, paused or placed here, with their project, run, worker, how long
// they have run and their memory reservation; a step that spans machines says which rank runs here.
import { Link, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import { StatusDot, compactTableSx, statusLabel } from '../../../components/ui';
import { formatDuration } from '../../../utils/format';
import { elapsedSeconds, rankText } from '../machineModel';

// Presentation only: the tone of a queue state.
const TONE = { running: 'running', waiting_for_memory: 'paused', queued: 'queued', paused: 'paused' };

export default function CurrentJobsTable({ jobs, machineId, now }) {
  if (!jobs.length) {
    return <Typography variant="body2" sx={{ color: 'text.secondary', pb: 1 }}>Nothing runs on this machine now.</Typography>;
  }
  return (
    <Table size="small" aria-label="Current jobs" sx={compactTableSx}>
      <TableHead>
        <TableRow>
          <TableCell>State</TableCell>
          <TableCell>Job</TableCell>
          <TableCell>Project</TableCell>
          <TableCell>Worker</TableCell>
          <TableCell>Running for</TableCell>
          <TableCell align="right">Reserved</TableCell>
          <TableCell sx={{ width: 60 }} />
        </TableRow>
      </TableHead>
      <TableBody>
        {jobs.map((j) => {
          const rank = rankText(j, machineId);
          const elapsed = elapsedSeconds(j.started_at, now);
          return (
            <TableRow key={j.job_id}>
              <TableCell>
                <StatusDot status={TONE[j.state] || j.state} label={statusLabel(j.state)} variant="inline" />
                {j.waiting_reason && <Typography component="span" sx={{ display: 'block', fontSize: 12, color: 'text.secondary' }}>{j.waiting_reason}</Typography>}
              </TableCell>
              <TableCell>
                {j.label}
                {rank && <Typography component="span" sx={{ display: 'block', fontSize: 12, color: 'text.secondary' }}>{rank}</Typography>}
              </TableCell>
              <TableCell>{j.project_name}</TableCell>
              <TableCell>{j.unit_id ? j.unit_id.split('/').slice(1).join('/') : '—'}</TableCell>
              <TableCell>{elapsed === null ? '—' : formatDuration(elapsed)}</TableCell>
              <TableCell align="right" sx={{ fontVariantNumeric: 'tabular-nums' }}>
                {`${Number(j.reserved_memory_gb).toLocaleString(undefined, { maximumFractionDigits: 1 })} GB`}
              </TableCell>
              <TableCell>
                <Link component={RouterLink} to={`/dashboard?tab=runs&run=${encodeURIComponent(j.execution_id)}`} underline="hover" sx={{ fontSize: 12 }}>Open</Link>
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}
