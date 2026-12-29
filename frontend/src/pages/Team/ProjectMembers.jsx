// Who is in the open project and with which role. A project admin adds people, changes their role and removes them.
import { useState } from 'react';
import { Alert, Box, Button, LinearProgress, MenuItem, Table, TableBody, TableCell, TableHead, TableRow, TextField, Typography } from '@mui/material';
import { DeleteOutlineOutlined } from '@mui/icons-material';
import { Panel } from '../../components/ui';
import ActionButton from '../../components/ui/ActionButton.jsx';
import Can from '../../components/ui/Can.jsx';
import InitialsAvatar from '../../components/ui/InitialsAvatar';
import { compactInputSx, compactTableSx } from '../../components/ui/compactStyles';
import { useApiData } from '../../hooks/useApiData';
import { apiService } from '../../services/api';
import { loadProjectPeople } from './api';
import { roleLabel } from './roles';

const roleItems = (roles) => roles.map((r) => <MenuItem key={r.id} value={r.id}>{roleLabel(roles, r.id)}</MenuItem>);

/** `act(action, doneText)` runs a change and shows its result; it resolves to true when it worked. */
export default function ProjectMembers({ roles, act, confirm }) {
  const { data, error, reload } = useApiData(loadProjectPeople, 'team:project');
  const [adding, setAdding] = useState({ user: '', role: 'developer' });
  if (error) return <Alert severity="error">Could not load the project's members: {error}</Alert>;
  if (!data) return <LinearProgress />;
  const { project, everyone, members, candidates } = data;
  const isAdmin = project.role === 'admin';
  const change = async (action, doneText) => { if (await act(action, doneText)) reload(); };

  const add = () => {
    const { name } = candidates.find((c) => c.id === adding.user);
    change(() => apiService.setProjectMember(project.id, adding.user, adding.role), `${name} added to ${project.name}.`);
    setAdding({ ...adding, user: '' });
  };
  const remove = async (m) => {
    const ok = await confirm({
      title: `Remove ${m.name} from ${project.name}?`,
      message: 'They lose access to its runs, models and data. You can add them again later.',
      confirmLabel: 'Remove', destructive: true,
    });
    if (ok) change(() => apiService.removeProjectMember(project.id, m.user_id), `${m.name} removed from ${project.name}.`);
  };

  return (
    <Panel variant="card" title={everyone ? project.name : `Members of ${project.name}`}>
      {everyone ? (
        <Typography variant="body2" sx={{ color: 'text.secondary' }}>
          Everyone can open this project, with their workspace role. To choose who sees your work, create a project of its own.
        </Typography>
      ) : (
        <Table size="small" aria-label={`Members of ${project.name}`} sx={compactTableSx}>
          <TableHead><TableRow><TableCell>Member</TableCell><TableCell>Role in this project</TableCell><TableCell /></TableRow></TableHead>
          <TableBody>
            {members.map((m) => (
              <TableRow key={m.user_id}>
                <TableCell>
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                    <InitialsAvatar name={m.name} id={m.user_id} size={26} twoLetters />
                    <Box sx={{ minWidth: 0 }}>
                      <Typography sx={{ fontSize: 12, fontWeight: 600 }} noWrap>{m.name}</Typography>
                      {m.email && <Typography sx={{ fontSize: 12, color: 'text.secondary' }} noWrap>{m.email}</Typography>}
                    </Box>
                  </Box>
                </TableCell>
                <TableCell>
                  {isAdmin ? (
                    <TextField select size="small" value={m.role} sx={{ width: 130, ...compactInputSx }}
                      slotProps={{ htmlInput: { 'aria-label': `Role of ${m.name} in ${project.name}` } }}
                      onChange={(e) => change(() => apiService.setProjectMember(project.id, m.user_id, e.target.value), `${m.name} is now ${roleLabel(roles, e.target.value)} in ${project.name}.`)}>
                      {roleItems(roles)}
                    </TextField>
                  ) : roleLabel(roles, m.role)}
                </TableCell>
                <TableCell align="right">
                  <Can action="admin" what="remove a project member"><ActionButton icon={DeleteOutlineOutlined} label="Remove" color="error"
                    aria-label={`Remove ${m.name} from ${project.name}`} onClick={() => remove(m)} /></Can>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      {!everyone && isAdmin && candidates.length > 0 && (
        <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 1 }}>
          <TextField select size="small" value={adding.user} sx={{ width: 220, ...compactInputSx }}
            slotProps={{ select: { displayEmpty: true }, htmlInput: { 'aria-label': 'Person to add' } }}
            onChange={(e) => setAdding({ ...adding, user: e.target.value })}>
            <MenuItem value="" disabled>Choose a person…</MenuItem>
            {candidates.map((c) => <MenuItem key={c.id} value={c.id}>{c.name}{c.email ? ` (${c.email})` : ''}</MenuItem>)}
          </TextField>
          <TextField select size="small" value={adding.role} sx={{ width: 130, ...compactInputSx }}
            slotProps={{ htmlInput: { 'aria-label': 'Their role in this project' } }}
            onChange={(e) => setAdding({ ...adding, role: e.target.value })}>
            {roleItems(roles)}
          </TextField>
          <Button variant="outlined" disabled={!adding.user} onClick={add}>Add to project</Button>
        </Box>
      )}
    </Panel>
  );
}
