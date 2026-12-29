// The runs that trained a model (/checkpoints): one row per run, newest first; a row opens that run's checkpoints
// (/runs/:executionId/checkpoints). Which runs train comes from each run's `run_kinds`.
import { Alert, Box, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { useNavigate } from 'react-router-dom';
import { Panel } from '../../../components/ui';
import { LIST_TABLE_SX, LIST_PANEL_BODY_SX } from '../../../components/ui/tableStyles';
import useApiData from '../../../hooks/useApiData';
import { utcDate } from '../time';
import { listRuns } from '../api';
import { runLine } from '../RunsView/runText';

const LIMIT = 200;

export default function CheckpointRuns() {
  const navigate = useNavigate();
  const runs = useApiData(() => listRuns(LIMIT), 'checkpoint-runs');
  const training = (runs.data || []).filter((r) => (r.run_kinds || []).includes('train'));
  const open = (r) => navigate(`/runs/${encodeURIComponent(r.execution_id)}/checkpoints`);

  if (runs.error) return <Alert severity="error">{runs.error}</Alert>;
  if (runs.loading && !runs.data) return <LinearProgress />;
  if (!training.length) {
    return (
      <Typography variant="body2" sx={{
        color: "text.secondary"
      }}>No run has trained a model yet. Run a pipeline with a training step to get checkpoints.</Typography>
    );
  }
  return (
    <Box sx={{ minWidth: 0 }}>
      <Panel title="Runs with checkpoints" bodySx={LIST_PANEL_BODY_SX}>
        <Table size="small" aria-label="Runs with checkpoints" sx={LIST_TABLE_SX}>
          <TableHead>
            <TableRow>
              <TableCell>Run</TableCell>
              <TableCell>Pipeline</TableCell>
              <TableCell>Result</TableCell>
              <TableCell>Started</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {training.map((r) => {
              const line = runLine(r);
              return (
                <TableRow
                  key={r.execution_id} hover tabIndex={0} role="link" aria-label={`Open the checkpoints of run ${r.run_number ?? ''}`}
                  onClick={() => open(r)} onKeyDown={(e) => { if (e.key === 'Enter') open(r); }} sx={{ cursor: 'pointer' }}
                >
                  <TableCell>{r.run_number != null ? `#${r.run_number}` : '—'}</TableCell>
                  <TableCell>{r.pipeline_name}</TableCell>
                  <TableCell sx={{ color: line.color }}>{line.text}</TableCell>
                  <TableCell>{r.started_at ? utcDate(r.started_at).toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' }) : '—'}</TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      </Panel>
    </Box>
  );
}
