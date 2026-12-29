// The course roster: the project's members (GET /projects/{id}/members).
import { Alert, Box, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Panel } from '../../components/ui';
import InitialsAvatar from '../../components/ui/InitialsAvatar';
import { useApiData } from '../../hooks/useApiData';
import { getRoster } from './api';
import { LIST_PANEL_BODY_SX } from '../../components/ui/tableStyles';

export default function RosterView() {
  const { data, error, loading } = useApiData(getRoster);
  if (loading) return <LinearProgress />;
  if (error) return <Alert severity="warning">Could not load the roster: {error}</Alert>;
  return (
    <Panel title={`Students (${data.length})`} bodySx={LIST_PANEL_BODY_SX}>
      {data.length === 0 ? <Typography
        variant="body2"
        sx={{
          color: "text.secondary",
          px: 2,
          pb: 1
        }}>No members yet.</Typography> : (
        <Table size="small" aria-label="Roster">
          <TableHead><TableRow><TableCell>Name</TableCell><TableCell>Email</TableCell><TableCell>Role</TableCell></TableRow></TableHead>
          <TableBody>
            {data.map((m) => (
              <TableRow key={m.user_id} hover>
                <TableCell><Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}><InitialsAvatar name={m.name} id={m.user_id} size={22} />{m.name}</Box></TableCell>
                <TableCell sx={{ color: 'text.secondary' }}>{m.email || '—'}</TableCell>
                <TableCell>{m.role}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </Panel>
  );
}
