// The steps that ran on a machine (D28 M6), the last to end first, filtered by status and time window, a page at a time.
import { useCallback, useState } from 'react';
import { Alert, Box, Link, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import { LoadMore, Panel, SegmentedControl, StatusDot, compactTableSx, statusLabel } from '../../../components/ui';
import { errorText } from '../../../hooks/useApiData';
import usePolling from '../../../hooks/usePolling';
import { formatDuration, formatTime } from '../../../utils/format';
import { getMachineSteps } from '../api';
import { HISTORY_STATUSES, HISTORY_WINDOWS, countsText, historyQuery, stepPath } from '../machineModel';

const REFRESH_MS = 60000;

export default function HistoryPanel({ machineId, counts }) {
  const [status, setStatus] = useState('all');
  const [hours, setHours] = useState('24');
  const [page, setPage] = useState({ items: [], next: null, error: null, loaded: false, extended: false });
  const [busy, setBusy] = useState(false);

  // The first page for the filters; later pages are appended by `more`. The refresh leaves a list that was read
  // further than its first page alone, so it does not jump back while someone scrolls it.
  const first = async (s = status, h = hours) => {
    try {
      const found = await getMachineSteps(machineId, historyQuery(s, h));
      setPage({ items: found.items, next: found.next_cursor, error: null, loaded: true, extended: false });
    } catch (err) {
      setPage({ items: [], next: null, error: errorText(err), loaded: true, extended: false });
    }
  };
  usePolling(() => (page.extended ? null : first()), { busy: false, fastMs: REFRESH_MS, idleMs: REFRESH_MS });
  const choose = (s, h) => { setStatus(s); setHours(h); first(s, h); };

  const more = useCallback(async () => {
    if (!page.next || busy) return;
    setBusy(true);
    try {
      const found = await getMachineSteps(machineId, historyQuery(status, hours, page.next));
      setPage((p) => ({ ...p, items: [...p.items, ...found.items], next: found.next_cursor, extended: true }));
    } catch (err) {
      setPage((p) => ({ ...p, error: errorText(err) }));
    } finally {
      setBusy(false);
    }
  }, [machineId, status, hours, page.next, busy]);

  const summary = countsText(counts);
  return (
    <Panel
      variant="card"
      title="History"
      actions={(
        <Box sx={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
          {summary && <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>{`last 24 h: ${summary}`}</Typography>}
          <SegmentedControl variant="pill" small value={status} onChange={(s) => choose(s, hours)} options={HISTORY_STATUSES} ariaLabel="Status" />
          <SegmentedControl variant="pill" small value={hours} onChange={(h) => choose(status, h)} options={HISTORY_WINDOWS} ariaLabel="Time window" />
        </Box>
      )}
      sx={{ pb: '6px' }}
    >
      {page.error && <Alert severity="error">Could not load the history: {page.error}</Alert>}
      {page.loaded && !page.error && !page.items.length && (
        <Typography variant="body2" sx={{ color: 'text.secondary', pb: 1 }}>No step that ran here ended in this window.</Typography>
      )}
      {page.items.length > 0 && (
        <Table size="small" aria-label="History" sx={compactTableSx}>
          <TableHead>
            <TableRow>
              <TableCell>Status</TableCell>
              <TableCell>Step</TableCell>
              <TableCell>Project</TableCell>
              <TableCell>Worker</TableCell>
              <TableCell>Ended</TableCell>
              <TableCell align="right">Took</TableCell>
              <TableCell sx={{ width: 60 }} />
            </TableRow>
          </TableHead>
          <TableBody>
            {page.items.map((s) => (
              <TableRow key={`${s.execution_id}:${s.node_id}`}>
                <TableCell><StatusDot status={s.status} label={statusLabel(s.status)} variant="inline" /></TableCell>
                <TableCell>
                  {s.label}
                  {s.error && <Typography component="span" title={s.error} sx={{ display: 'block', fontSize: 11, color: 'error.main', maxWidth: 420, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{s.error}</Typography>}
                </TableCell>
                <TableCell>{s.project_name}</TableCell>
                <TableCell>{s.unit_id ? s.unit_id.split('/').slice(1).join('/') : '—'}</TableCell>
                <TableCell>{formatTime(s.ended_at)}</TableCell>
                <TableCell align="right">{formatDuration(s.duration_seconds) || '—'}</TableCell>
                <TableCell>
                  <Link component={RouterLink} to={stepPath(s)} underline="hover" sx={{ fontSize: 12 }}>Open</Link>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      {page.next && <LoadMore onMore={more} busy={busy} />}
    </Panel>
  );
}
