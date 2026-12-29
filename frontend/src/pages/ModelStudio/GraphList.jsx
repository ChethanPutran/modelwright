// The project's model graphs (/studio/models), like the data pipelines list: a row opens the graph in Model Studio
// (/studio/models/:graphId); New model, Rename… and Delete… act in place. /studio/models/new is an unsaved working copy.
import { useState } from 'react';
import { Alert, Box, Button, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Add as AddIcon } from '@mui/icons-material';
import { useNavigate } from 'react-router-dom';
import RowName from '../../components/ui/RowName';
import { DesignIcon, Panel, ToolbarActions, useConfirm } from '../../components/ui';
import Can from '../../components/ui/Can.jsx';
import useApiData from '../../hooks/useApiData';
import { apiService } from '../../services/api';
import { formatAgo } from '../../utils/format';
import { runAction, runGuardedDelete } from '../../utils/plannedAction';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { blankTemplate } from './blankTemplate';
import { DeleteOutlineOutlined, DriveFileRenameOutline } from '@mui/icons-material';
import { LIST_PANEL_BODY_SX } from '../../components/ui/tableStyles';

export default function ModelGraphs() {
  const navigate = useNavigate();
  const list = useApiData(() => apiService.listModelGraphs(), 'model-graphs|list');
  const [notice, setNotice] = useState(null);
  const [confirm, confirmDialog] = useConfirm();
  const items = Array.isArray(list.data) ? list.data : [];
  const pathOf = (id) => `/studio/models/${encodeURIComponent(id)}`;
  const open = (id) => navigate(pathOf(id));

  // A new model starts from the blank graph, as the studio's own new working copy does.
  const create = async () => {
    const name = await confirm({ title: 'New model', input: { label: 'Name' }, confirmLabel: 'Create' });
    if (!name) return;
    const outcome = await runAction(async () => {
      const templates = await apiService.getModelTemplates();
      const starter = blankTemplate(templates);
      if (!starter) throw new Error('There is no starter graph to create a model from');
      return apiService.createModelGraph({ ...structuredClone(starter.package), name });
    });
    if (outcome.data) open(outcome.data.id);
    else setNotice(outcome);
  };
  const rename = async (g) => {
    const name = await confirm({ title: `Rename ${g.name}`, input: { label: 'Name', value: g.name }, confirmLabel: 'Rename' });
    if (!name || name === g.name) return;
    setNotice(await runAction(async () => {
      const full = await apiService.getModelGraph(g.id);
      return apiService.saveModelGraph(g.id, { ...full.package, name }, full.revision);
    }, `Renamed to ${name}.`));
    list.reload();
  };
  const remove = async (g) => {
    const ok = await confirm({
      title: `Delete ${g.name}?`,
      message: 'The graph and its revisions are deleted. Recipes bound to it keep their settings but lose the graph.',
      confirmLabel: 'Delete', destructive: true,
    });
    if (!ok) return;
    setNotice(await runGuardedDelete((force) => apiService.deleteModelGraph(g.id, force), confirm, `Deleted ${g.name}.`));
    list.reload();
  };
  const stop = (fn) => (e) => { e.stopPropagation(); fn(); };

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2, maxWidth: 1200 }}>
      <ToolbarActions>
        {/* The task wizard picks the modality, task and data, then starts from a matching graph. */}
        <Can action="write" what="create a model graph"><Button variant="outlined" onClick={() => navigate('/new')}>Task wizard</Button></Can>
        <Can action="write" what="create a model graph"><Button variant="contained" startIcon={<AddIcon />} onClick={create}>New model</Button></Can>
      </ToolbarActions>
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}
      {list.error && <Alert severity="error">{list.error}</Alert>}
      <Panel title="Models" bodySx={LIST_PANEL_BODY_SX}>
        {list.loading && <LinearProgress />}
        {!list.loading && items.length === 0 ? (
          <Typography
            variant="body2"
            sx={{
              color: "text.secondary",
              px: 2,
              pb: 1.5
            }}>
            No model graphs yet. Create one, or start from a template in the studio.
          </Typography>
        ) : (
          <Table size="small" aria-label="Model graphs">
            <TableHead>
              <TableRow>
                <TableCell>Name</TableCell>
                <TableCell align="right">Revisions</TableCell>
                <TableCell>Updated</TableCell>
                <TableCell />
              </TableRow>
            </TableHead>
            <TableBody>
              {items.map((g) => (
                <TableRow key={g.id} hover sx={{ cursor: 'pointer' }} onClick={() => open(g.id)}>
                  <TableCell sx={{ fontWeight: 600 }}>
                    <Box component="span" sx={{ display: 'inline-flex', alignItems: 'center', gap: '8px' }}><DesignIcon name="models" size={15} color="primary.main" /><RowName to={pathOf(g.id)}>{g.name}</RowName></Box>
                  </TableCell>
                  <TableCell align="right">{g.revision_count}</TableCell>
                  <TableCell sx={{ whiteSpace: 'nowrap' }}>{formatAgo(g.updated_at)}</TableCell>
                  <TableCell align="right" sx={{ whiteSpace: 'nowrap' }}>
                    <Box sx={{ display: 'inline-flex', gap: 0.75 }}>
                      <Can action="write" what="rename a model graph"><ActionButton icon={DriveFileRenameOutline} label="Rename…" aria-label={`Rename ${g.name}`} onClick={stop(() => rename(g))}/></Can>
                      <Can action="write" what="delete a model graph"><ActionButton icon={DeleteOutlineOutlined} label="Delete…" color="error" aria-label={`Delete ${g.name}`} onClick={stop(() => remove(g))}/></Can>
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
