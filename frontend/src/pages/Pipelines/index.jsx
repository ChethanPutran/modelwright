// The project's saved pipelines (d21 "Workspace"), like the data pipelines list: a row opens the pipeline on the canvas;
// New pipeline, Rename… and Delete… act in place. Its overview (runs, recipes, revisions) is /pipelines/:id/overview.
import { useState } from 'react';
import { Alert, Box, Button, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Add as AddIcon } from '@mui/icons-material';
import { Link as RouterLink, useNavigate } from 'react-router-dom';
import RowName from '../../components/ui/RowName';
import { Panel, StatusDot, ToolbarActions, smallButtonSx, useConfirm } from '../../components/ui';
import Can from '../../components/ui/Can.jsx';
import useApiData from '../../hooks/useApiData';
import { formatAgo } from '../../utils/format';
import { runAction, runGuardedDelete } from '../../utils/plannedAction';
import { createDefinition, deleteDefinition, getDefinition, listDefinitions, saveDefinition } from '../Dashboard/components/builder/api';
import { unsavedSteps } from '../Dashboard/components/builder/savedCanvas';
import { readPersistentState } from '../../hooks/usePersistentState';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined, DriveFileRenameOutline } from '@mui/icons-material';
import { LIST_PANEL_BODY_SX } from '../../components/ui/tableStyles';

export default function Pipelines() {
  const navigate = useNavigate();
  const list = useApiData(listDefinitions, 'pipelines|list');
  const [notice, setNotice] = useState(null);
  const [confirm, confirmDialog] = useConfirm();
  const [waiting] = useState(() => unsavedSteps(readPersistentState('builder.pipeline', [], Array.isArray)));
  const items = Array.isArray(list.data) ? list.data : [];
  const pathOf = (id) => `/pipelines/${encodeURIComponent(id)}`;
  const open = (id) => navigate(pathOf(id));

  const create = async () => {
    const name = await confirm({ title: 'New pipeline', input: { label: 'Name' }, confirmLabel: 'Create' });
    if (!name) return;
    const outcome = await runAction(() => createDefinition(name, { nodes: [], edges: [] }));
    if (outcome.data) open(outcome.data.id);
    else setNotice(outcome);
  };
  const rename = async (p) => {
    const name = await confirm({ title: `Rename ${p.name}`, input: { label: 'Name', value: p.name }, confirmLabel: 'Rename' });
    if (!name || name === p.name) return;
    setNotice(await runAction(async () => saveDefinition({ ...(await getDefinition(p.id)), name }), `Renamed to ${name}.`));
    list.reload();
  };
  const remove = async (p) => {
    const ok = await confirm({
      title: `Delete ${p.name}?`,
      message: 'The saved pipeline is deleted. Its runs and everything they wrote are kept.',
      confirmLabel: 'Delete', destructive: true,
    });
    if (!ok) return;
    setNotice(await runGuardedDelete((force) => deleteDefinition(p.id, force), confirm, `Deleted ${p.name}.`));
    list.reload();
  };
  const stop = (fn) => (e) => { e.stopPropagation(); fn(); };

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2, maxWidth: 1200 }}>
      <ToolbarActions>
        <Can action="write" what="create a pipeline"><Button variant="contained" startIcon={<AddIcon />} onClick={create}>New pipeline</Button></Can>
      </ToolbarActions>
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}
      {waiting > 0 && (
        <Alert severity="info" action={<Button color="inherit" size="small" component={RouterLink} to="/dashboard?tab=builder">Open the canvas</Button>}>
          {`The canvas has ${waiting} step${waiting === 1 ? '' : 's'} not saved as a pipeline yet. Run or Save on the canvas adds the pipeline here.`}
        </Alert>
      )}
      {list.error && <Alert severity="error">{list.error}</Alert>}
      <Panel title="Pipelines" bodySx={LIST_PANEL_BODY_SX}>
        {list.loading && <LinearProgress />}
        {!list.loading && items.length === 0 ? (
          <Typography
            variant="body2"
            sx={{
              color: "text.secondary",
              px: 2,
              pb: 1.5
            }}>
            No pipelines yet. Create one, then add steps on the canvas.
          </Typography>
        ) : (
          <Table size="small" aria-label="Pipelines">
            <TableHead>
              <TableRow>
                <TableCell>Name</TableCell>
                <TableCell align="right">Steps</TableCell>
                <TableCell>Last run</TableCell>
                <TableCell>Edited</TableCell>
                <TableCell />
              </TableRow>
            </TableHead>
            <TableBody>
              {items.map((p) => (
                <TableRow key={p.id} hover sx={{ cursor: 'pointer' }} onClick={() => open(p.id)}>
                  <TableCell sx={{ fontWeight: 600 }}><RowName to={pathOf(p.id)}>{p.name}</RowName></TableCell>
                  <TableCell align="right">{p.nodes}</TableCell>
                  <TableCell>{p.last_run ? <StatusDot status={p.last_run.status} label={`#${p.last_run.run_number} ${p.last_run.status}`} /> : '—'}</TableCell>
                  <TableCell sx={{ whiteSpace: 'nowrap' }}>{formatAgo(p.updated_at)}{p.updated_by?.name ? ` · ${p.updated_by.name}` : ''}</TableCell>
                  <TableCell align="right" sx={{ whiteSpace: 'nowrap' }}>
                    <Box sx={{ display: 'inline-flex', gap: 0.75 }}>
                      <Button size="small" variant="outlined" sx={smallButtonSx} component={RouterLink} to={`/pipelines/${encodeURIComponent(p.id)}/overview`}
                        aria-label={`Overview of ${p.name}`} onClick={(e) => e.stopPropagation()}>Overview</Button>
                      <Can action="write" what="rename a pipeline"><ActionButton icon={DriveFileRenameOutline} label="Rename…" aria-label={`Rename ${p.name}`} onClick={stop(() => rename(p))}/></Can>
                      <Can action="write" what="delete a pipeline"><ActionButton icon={DeleteOutlineOutlined} label="Delete…" color="error" aria-label={`Delete ${p.name}`} onClick={stop(() => remove(p))}/></Can>
                    </Box>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Panel>
      {confirmDialog}
    </Box>
  );
}
