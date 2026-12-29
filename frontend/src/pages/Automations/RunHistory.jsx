// An automation's firings (GET /automations/{id}/runs): when, what triggered it, the pipeline run and the outcome.
import { Link, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import { Panel } from '../../components/ui';
import { COMPACT_TABLE_SX } from '../../components/ui/tableStyles';
import { formatSpan } from '../../utils/format';

// AutomationRun.result → mark and colour of the result (presentation only).
const RESULT_LOOK = {
  promoted: ['✓', 'success.main'],
  succeeded: ['✓', 'success.main'],
  kept_for_review: ['●', 'text.secondary'],
  skipped: ['–', 'text.secondary'],
  failed: ['✕', 'error.main'],
  running: ['●', 'info.main'],
};

/** "Mon 15 Dec 01:00" in local time. */
const startedText = (iso) => {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  const day = d.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' }).replace(',', '');
  return `${day} ${d.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })}`;
};

export default function RunHistory({ runs, error }) {
  return (
    <Panel title="Run history" headerSx={{ pt: '14px', pb: '10px' }} bodySx={{ pb: '6px' }}>
      {error && <Typography
        variant="body2"
        sx={{
          color: "error.main",
          pb: 1
        }}>{error}</Typography>}
      {!error && runs.length === 0 ? (
        <Typography
          variant="body2"
          sx={{
            color: "text.secondary",
            pb: 1.5
          }}>It has not run yet.</Typography>
      ) : (
        <Table size="small" aria-label="Run history" sx={COMPACT_TABLE_SX}>
          <TableHead>
            <TableRow>
              <TableCell>Started</TableCell>
              <TableCell>Trigger</TableCell>
              <TableCell>Run</TableCell>
              <TableCell>Result</TableCell>
              <TableCell align="right">Duration</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {runs.map((r) => {
              const [mark, color] = RESULT_LOOK[r.result] || RESULT_LOOK.skipped;
              return (
                <TableRow key={r.id}>
                  <TableCell sx={{ whiteSpace: 'nowrap' }}>{startedText(r.started_at)}</TableCell>
                  <TableCell>{r.trigger_summary}</TableCell>
                  <TableCell>
                    {r.execution_id
                      ? <Link component={RouterLink} to="/dashboard?tab=runs" underline="hover" sx={{ color: 'primary.dark' }}>{`#${r.run_number ?? r.execution_id.slice(0, 6)}`}</Link>
                      : '—'}
                  </TableCell>
                  <TableCell sx={{ color }}>{`${mark} ${r.result_text}`}</TableCell>
                  <TableCell align="right">{formatSpan(r.duration_seconds)}</TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      )}
    </Panel>
  );
}
