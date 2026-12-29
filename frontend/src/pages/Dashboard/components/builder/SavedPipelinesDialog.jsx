// The project's saved pipelines (GET /pipelines/definitions), opened from the canvas toolbar: Open loads one on the
// canvas (?pipeline=<id>), Rename… saves it under a new name, Delete… removes it (its runs are kept).
import { useState } from 'react';
import { Link as RouterLink } from 'react-router-dom';
import {
  Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, LinearProgress, Table, TableBody, TableCell, TableHead,
  TableRow, Typography,
} from '@mui/material';
import { StatusDot, smallButtonSx, useConfirm } from '../../../../components/ui';
import useApiData from '../../../../hooks/useApiData';
import { formatAgo } from '../../../../utils/format';
import { runAction, runGuardedDelete } from '../../../../utils/plannedAction';
import { deleteDefinition, getDefinition, listDefinitions, saveDefinition } from './api';
import Can from '../../../../components/ui/Can.jsx';
import ActionButton from '../../../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined, DriveFileRenameOutline } from '@mui/icons-material';

export default function SavedPipelinesDialog({ currentId, onOpen, onDeleted, onRenamed, onClose }) {
  const saved = useApiData(listDefinitions);
  const [notice, setNotice] = useState(null);
  const [confirm, confirmDialog] = useConfirm();

  const rename = async (d) => {
    const name = await confirm({ title: `Rename ${d.name}`, input: { label: 'Name', value: d.name }, confirmLabel: 'Rename' });
    if (!name || name === d.name) return;
    const outcome = await runAction(async () => saveDefinition({ ...(await getDefinition(d.id)), name }), `Renamed to ${name}.`);
    setNotice(outcome);
    if (outcome.severity === 'success') onRenamed?.(d.id);
    saved.reload();
  };
  const remove = async (d) => {
    const ok = await confirm({
      title: `Delete ${d.name}?`,
      message: 'The saved pipeline is deleted. Its runs and everything they wrote are kept.',
      confirmLabel: 'Delete', destructive: true,
    });
    if (!ok) return;
    const outcome = await runGuardedDelete((force) => deleteDefinition(d.id, force), confirm, `Deleted ${d.name}.`);
    setNotice(outcome);
    if (outcome.severity === 'success') onDeleted?.(d.id);
    saved.reload();
  };

  return (
    <Dialog open onClose={onClose} maxWidth="md" fullWidth aria-labelledby="saved-pipelines-title">
      <DialogTitle id="saved-pipelines-title" sx={{ fontSize: 15 }}>Saved pipelines</DialogTitle>
      <DialogContent sx={{ px: 0 }}>
        {saved.loading && <LinearProgress />}
        {saved.error && <Alert severity="error" sx={{ mx: 3 }}>{saved.error}</Alert>}
        {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)} sx={{ mx: 3, mb: 1 }}>{notice.text}</Alert>}
        {saved.data?.length === 0 ? (
          <Typography
            variant="body2"
            sx={{
              color: "text.secondary",
              px: 3
            }}>
            No saved pipelines yet. Run a pipeline from the canvas to save it in this project.
          </Typography>
        ) : (
          <Table size="small" aria-label="Saved pipelines">
            <TableHead>
              <TableRow>
                <TableCell sx={{ pl: 3 }}>Pipeline</TableCell>
                <TableCell align="right">Steps</TableCell>
                <TableCell>Last run</TableCell>
                <TableCell>Edited</TableCell>
                <TableCell />
              </TableRow>
            </TableHead>
            <TableBody>
              {(saved.data || []).map((d) => (
                <TableRow key={d.id} selected={d.id === currentId}>
                  <TableCell sx={{ pl: 3, fontWeight: 600 }}>{d.name}</TableCell>
                  <TableCell align="right">{d.nodes}</TableCell>
                  <TableCell>
                    {d.last_run ? <StatusDot status={d.last_run.status} label={`#${d.last_run.run_number} ${d.last_run.status}`} /> : '—'}
                  </TableCell>
                  <TableCell sx={{ whiteSpace: 'nowrap' }}>{formatAgo(d.updated_at)}{d.updated_by?.name ? ` · ${d.updated_by.name}` : ''}</TableCell>
                  <TableCell align="right" sx={{ whiteSpace: 'nowrap', pr: 3 }}>
                    <Box sx={{ display: 'inline-flex', gap: 0.75 }}>
                      <Button size="small" variant="outlined" sx={smallButtonSx} aria-label={`Open ${d.name}`}
                        disabled={d.id === currentId} onClick={() => onOpen(d.id)}>Open</Button>
                      <Button size="small" variant="outlined" sx={smallButtonSx} component={RouterLink} to={`/pipelines/${encodeURIComponent(d.id)}/overview`} aria-label={`Details of ${d.name}`}>Details</Button>
                      <Can action="write" what="rename a pipeline"><ActionButton icon={DriveFileRenameOutline} label="Rename…" aria-label={`Rename ${d.name}`} onClick={() => rename(d)}/></Can>
                      <Can action="write" what="delete a pipeline"><ActionButton icon={DeleteOutlineOutlined} label="Delete…" color="error" aria-label={`Delete ${d.name}`}
                        onClick={() => remove(d)}/></Can>
                    </Box>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </DialogContent>
      <DialogActions>
        <Button variant="outlined" onClick={onClose}>Close</Button>
      </DialogActions>
      {confirmDialog}
    </Dialog>
  );
}
