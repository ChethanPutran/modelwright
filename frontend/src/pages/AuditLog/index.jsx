// Audit log (d21 "AuditLog"): who changed what, filterable, newest first, with details and CSV export.
import { useCallback, useState } from 'react';
import {
  Alert, Box, Button, LinearProgress, Link, Paper, Table, TableBody, TableCell, TableHead, TableRow, Typography,
} from '@mui/material';
import { Callout, PageHeading, Pill, compactTableSx, designPageSx, smallButtonSx } from '../../components/ui';
import WorkspaceSettingsPane from '../../components/WorkspaceSettingsPane';
import { MONO_STACK } from '../../components/Theme';
import InitialsAvatar from '../../components/ui/InitialsAvatar';
import { useApiData } from '../../hooks/useApiData';
import { errorText } from '../../utils/plannedAction';
import { formatEventTime } from '../../utils/format';
import { exportEvents, getEvents, loadFacets } from './api';
import AuditFilters from './AuditFilters';
import { queryOf } from './filters';
import EventDetailsDialog from './EventDetailsDialog';

const PAGE = 12;

// Presentation only: the chip tone of an action, by what kind of change it is.
const actionTone = (action) => {
  if (/deleted|revoked|removed|disabled/.test(action)) return 'error';
  if (/rotated|stopped/.test(action)) return 'warning';
  if (/role_changed|token_created|invite/.test(action)) return 'info';
  if (/promoted|deployment_created|created|added|enabled|installed|imported|started/.test(action)) return 'success';
  return 'neutral';
};

export default function AuditLog() {
  const { data: meta, error: metaError, loading: metaLoading } = useApiData(loadFacets);
  const [filters, setFilters] = useState({ actor_id: '', action: '', resource_type: '', window: '7' });
  // Cursors of the pages before the current one; the current page's cursor is the last entry.
  const [cursors, setCursors] = useState([null]);
  const [details, setDetails] = useState(null);
  const [message, setMessage] = useState(null);

  const cursor = cursors[cursors.length - 1];
  const loadPage = useCallback(
    () => getEvents({ ...queryOf(filters), limit: PAGE, cursor: cursor || undefined }),
    [filters, cursor],
  );
  const { data: page, error, loading } = useApiData(loadPage);

  const changeFilters = (next) => { setFilters(next); setCursors([null]); };

  const download = async () => {
    try {
      const blob = await exportEvents(queryOf(filters));
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'audit-log.csv';
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setMessage({ severity: 'error', text: errorText(err) });
    }
  };

  if (metaLoading) return <><WorkspaceSettingsPane active="audit" /><LinearProgress /></>;
  if (metaError) return <><WorkspaceSettingsPane active="audit" /><Alert severity="error">Could not load the audit log: {metaError}</Alert></>;
  const { facets, users } = meta;
  const actionLabel = (id) => facets.actions.find((a) => a.id === id)?.label || id.replace(/_/g, ' ');
  const items = page?.items || [];
  const first = (cursors.length - 1) * PAGE + 1;

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '12px', minWidth: 0, ...designPageSx(14, 20) }}>
      <WorkspaceSettingsPane active="audit" />
      <PageHeading title="Audit log" subtitle="Every change to projects, models, deployments, access and secrets">
        <Button variant="outlined" onClick={download}>Export CSV</Button>
      </PageHeading>

      {message && <Alert severity={message.severity} onClose={() => setMessage(null)}>{message.text}</Alert>}

      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <AuditFilters filters={filters} onChange={changeFilters} facets={facets} users={users} />
        <Box sx={{ flexGrow: 1 }} />
        {page && <Typography sx={{ fontSize: 12, color: 'text.secondary', whiteSpace: 'nowrap' }}>{`${page.total} events`}</Typography>}
      </Box>

      <Paper variant="outlined" sx={{ borderRadius: '10px', overflow: 'hidden', overflowX: { xs: 'auto', lg: 'hidden' } }}>
        {loading && <LinearProgress />}
        {error && <Alert severity="error">{error}</Alert>}
        {!loading && !error && items.length === 0 && (
          <Typography
            variant="body2"
            sx={{
              color: "text.secondary",
              p: 2
            }}>No events match these filters.</Typography>
        )}
        {items.length > 0 && (
          <Table size="small" aria-label="Audit events" sx={compactTableSx}>
            <TableHead>
              <TableRow>
                <TableCell>Time</TableCell>
                <TableCell>Actor</TableCell>
                <TableCell>Action</TableCell>
                <TableCell>Resource</TableCell>
                <TableCell>IP / client</TableCell>
                <TableCell />
              </TableRow>
            </TableHead>
            <TableBody>
              {items.map((ev) => (
                <TableRow key={ev.id}>
                  <TableCell sx={{ whiteSpace: 'nowrap', color: 'text.secondary' }}>{formatEventTime(ev.at)}</TableCell>
                  <TableCell sx={{ whiteSpace: 'nowrap' }}>
                    <Box sx={{ display: 'inline-flex', alignItems: 'center', gap: '7px' }}>
                      <InitialsAvatar name={ev.actor?.name} id={ev.actor?.id} initials={ev.actor?.initials} size={22} twoLetters />
                      {ev.actor?.name}
                    </Box>
                  </TableCell>
                  <TableCell sx={{ whiteSpace: 'nowrap' }}>
                    <Pill shape="tag" tone={actionTone(ev.action)} label={actionLabel(ev.action)} />
                    {ev.outcome !== 'success' && (
                      <Typography component="span" sx={{ ml: 1, fontSize: 12, color: 'error.main' }}>{ev.outcome}</Typography>
                    )}
                  </TableCell>
                  <TableCell>{ev.summary}</TableCell>
                  <TableCell sx={{ fontFamily: MONO_STACK, fontSize: '12px !important', lineHeight: '1.55 !important', color: 'text.secondary' }}>
                    {[ev.ip, ev.client].filter(Boolean).join(' · ')}
                  </TableCell>
                  <TableCell>
                    <Link
                      component="button"
                      underline="none"
                      onClick={() => setDetails(ev.id)}
                      sx={{
                        color: "primary.dark",
                        fontSize: 12
                      }}>Details</Link>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Paper>

      <Box sx={{ display: 'flex', alignItems: 'center', gap: '10px', fontSize: 12, lineHeight: 'normal', color: 'text.secondary' }}>
        <span>{items.length ? `Showing ${first}–${first + items.length - 1} of ${page.total}` : ''}</span>
        <Box sx={{ flexGrow: 1 }} />
        <Button size="small" variant="outlined" sx={smallButtonSx} onClick={() => cursors.length > 1 && setCursors(cursors.slice(0, -1))}>Previous</Button>
        <Button size="small" variant="outlined" sx={smallButtonSx} onClick={() => page?.next_cursor && setCursors([...cursors, page.next_cursor])}>Next</Button>
      </Box>

      <Callout tone="neutral" sx={{ p: '9px 12px', bgcolor: 'background.note', lineHeight: 1.45 }}>
        {`Events are kept for ${facets.retention_days} days and can't be edited or deleted, even by owners. Secret values `
          + 'are never written to the log.'}
      </Callout>

      {details && <EventDetailsDialog eventId={details} actionLabel={actionLabel} onClose={() => setDetails(null)} />}
    </Box>
  );
}
