// "Details" of one audit event: request id, before / after of each changed field, and extra context.
import { useCallback } from 'react';
import {
  Alert, Button, Dialog, DialogActions, DialogContent, DialogTitle, LinearProgress, Table, TableBody, TableCell,
  TableHead, TableRow, Typography,
} from '@mui/material';
import { useApiData } from '../../hooks/useApiData';
import { formatTime } from '../../utils/format';
import { getEvent } from './api';
import KeyValueList from '../../components/ui/KeyValueList';


export default function EventDetailsDialog({ eventId, actionLabel, onClose }) {
  const load = useCallback(() => getEvent(eventId), [eventId]);
  const { data, error, loading } = useApiData(load);
  const ev = data?.event;
  const changes = Object.entries(data?.changes || {});
  const context = Object.entries(data?.context || {});
  return (
    <Dialog open onClose={onClose} maxWidth="sm" fullWidth>
      <DialogTitle>Event details</DialogTitle>
      <DialogContent>
        {loading && <LinearProgress />}
        {error && <Alert severity="error">{error}</Alert>}
        {ev && (
          <>
            <KeyValueList
              rows={[
                ['Time', formatTime(ev.at)],
                ['Actor', `${ev.actor?.name || ''}${ev.actor?.kind && ev.actor.kind !== 'user' ? ` (${ev.actor.kind.replace(/_/g, ' ')})` : ''}`],
                ['Action', actionLabel(ev.action)],
                ['Resource', `${ev.resource_type} · ${ev.resource_label}`],
                ['Outcome', ev.outcome],
                ['IP / client', [ev.ip, ev.client].filter(Boolean).join(' · ')],
                ['Project', ev.project_id],
                ['Request id', data.request_id && <code>{data.request_id}</code>],
                ...context,
              ]}
            />
            {changes.length > 0 ? (
              <Table size="small" sx={{ mt: 2 }} aria-label="Changes">
                <TableHead>
                  <TableRow><TableCell>Field</TableCell><TableCell>Before</TableCell><TableCell>After</TableCell></TableRow>
                </TableHead>
                <TableBody>
                  {changes.map(([field, c]) => (
                    <TableRow key={field}><TableCell>{field}</TableCell><TableCell>{c.before ?? '—'}</TableCell><TableCell>{c.after ?? '—'}</TableCell></TableRow>
                  ))}
                </TableBody>
              </Table>
            ) : (
              <Typography
                variant="caption"
                component="div"
                sx={{
                  color: "text.secondary",
                  mt: 1.5
                }}>No field changes recorded for this action.</Typography>
            )}
          </>
        )}
      </DialogContent>
      <DialogActions><Button onClick={onClose}>Close</Button></DialogActions>
    </Dialog>
  );
}
