// The project's saved training recipes; opening one goes to its editor. New Recipe… creates one from the backend's
// form and opens it; Delete… removes one. Federated training (the Federated screen, item "Recipes") opens from the
// toolbar.
import { useState } from 'react';
import { Alert, Box, Button, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Add as AddIcon } from '@mui/icons-material';
import { Link as RouterLink, useNavigate } from 'react-router-dom';
import RowName from '../../components/ui/RowName';
import { FormDialog, Panel, ToolbarActions, useConfirm } from '../../components/ui';
import useApiData from '../../hooks/useApiData';
import { formatTime } from '../../utils/format';
import { runGuardedDelete } from '../../utils/plannedAction';
import { createRecipe, deleteRecipe, getRecipeCreateForm, listRecipes } from './api';
import Can from '../../components/ui/Can.jsx';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined } from '@mui/icons-material';
import { LIST_PANEL_BODY_SX } from '../../components/ui/tableStyles';

export default function RecipeList() {
  const navigate = useNavigate();
  const recipes = useApiData(listRecipes);
  const [creating, setCreating] = useState(false);
  const [notice, setNotice] = useState(null);
  const [confirm, confirmDialog] = useConfirm();
  const pathOf = (id) => `/recipes/${encodeURIComponent(id)}`;
  const open = (id) => navigate(pathOf(id));
  const remove = async (e, r) => {
    e.stopPropagation();
    const ok = await confirm({
      title: `Delete ${r.name}?`,
      message: 'The recipe and its revisions are deleted. Runs and sweeps it started keep their results.',
      confirmLabel: 'Delete', destructive: true,
    });
    if (!ok) return;
    setNotice(await runGuardedDelete((force) => deleteRecipe(r.id, force), confirm, `Deleted ${r.name}.`));
    recipes.reload();
  };
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2, maxWidth: 1280 }}>
      <ToolbarActions>
        <Button variant="outlined" component={RouterLink} to="/federated">Federated Training</Button>
        <Can action="write" what="create a recipe"><Button variant="contained" startIcon={<AddIcon />} onClick={() => setCreating(true)}>New Recipe…</Button></Can>
      </ToolbarActions>
      {recipes.loading && <LinearProgress />}
      {recipes.error && <Alert severity="error">{recipes.error}</Alert>}
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}
      <Panel title="Training recipes" bodySx={LIST_PANEL_BODY_SX}>
        {recipes.data?.length === 0 ? (
          <Typography
            variant="body2"
            sx={{
              color: "text.secondary",
              px: 2,
              pb: 1.5
            }}>No recipes yet.</Typography>
        ) : (
          <Table size="small" aria-label="Recipes">
            <TableHead>
              <TableRow>
                <TableCell>Recipe</TableCell>
                <TableCell align="right">Revision</TableCell>
                <TableCell>Model graph</TableCell>
                <TableCell>Dataset</TableCell>
                <TableCell>Updated</TableCell>
                <TableCell />
              </TableRow>
            </TableHead>
            <TableBody>
              {(recipes.data || []).map((r) => (
                <TableRow key={r.id} hover sx={{ cursor: 'pointer' }} onClick={() => open(r.id)}>
                  <TableCell sx={{ fontWeight: 600, maxWidth: 280, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title=<RowName to={pathOf(r.id)}>{r.name}</RowName>><RowName to={pathOf(r.id)}>{r.name}</RowName></TableCell>
                  <TableCell align="right">{r.revision}</TableCell>
                  <TableCell title={r.model_graph_id || undefined}>{r.model_graph_name || r.model_graph_id || '—'}</TableCell>
                  <TableCell title={r.dataset_id || undefined}>{r.dataset_name || r.dataset_id || '—'}</TableCell>
                  <TableCell>{formatTime(r.updated_at)}</TableCell>
                  <TableCell align="right">
                    <Can action="write" what="delete a recipe"><ActionButton icon={DeleteOutlineOutlined} label="Delete…" color="error" aria-label={`Delete ${r.name}`}
                      onClick={(e) => remove(e, r)}/></Can>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Panel>
      {creating && (
        <FormDialog title="New recipe" loadForm={getRecipeCreateForm} onSubmit={createRecipe}
          onClose={() => setCreating(false)} onDone={(created) => { setCreating(false); open(created.id); }} />
      )}
      {confirmDialog}
    </Box>
  );
}
