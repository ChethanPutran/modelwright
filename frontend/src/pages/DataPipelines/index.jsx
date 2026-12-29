// The project's data pipelines (d21 "DataPipeline"): each turns a source into a dataset. A row opens its editor;
// Rename… and Delete… act on it in place.
import { useEffect, useState } from 'react';
import { Alert, Box, Button, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Add as AddIcon } from '@mui/icons-material';
import { useNavigate } from 'react-router-dom';
import RowName from '../../components/ui/RowName';
import { DesignIcon, Panel, ToolbarActions, useConfirm } from '../../components/ui';
import { errorText, runAction, runGuardedDelete } from '../../utils/plannedAction';
import { formatTime } from '../../utils/format';
import { createDataPipeline, deleteDataPipeline, getDataPipeline, listDataPipelines, saveDataPipeline } from './api';
import Can from '../../components/ui/Can.jsx';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined, DriveFileRenameOutline } from '@mui/icons-material';
import { LIST_PANEL_BODY_SX } from '../../components/ui/tableStyles';

export default function DataPipelines() {
  const navigate = useNavigate();
  const [state, setState] = useState({ loading: true, items: [], error: null });
  const [notice, setNotice] = useState(null);
  const [version, setVersion] = useState(0); // bump to list again
  const [confirm, confirmDialog] = useConfirm();

  useEffect(() => {
    let cancelled = false;
    listDataPipelines()
      .then((items) => { if (!cancelled) setState({ loading: false, items: Array.isArray(items) ? items : [], error: null }); })
      .catch((e) => { if (!cancelled) setState({ loading: false, items: [], error: errorText(e) }); });
    return () => { cancelled = true; };
  }, [version]);

  const create = async () => {
    const name = await confirm({ title: 'New data pipeline', input: { label: 'Name' }, confirmLabel: 'Create' });
    if (!name) return;
    const outcome = await runAction(() => createDataPipeline(name));
    if (outcome.data) navigate(`/data-pipelines/${encodeURIComponent(outcome.data.id)}`);
    else setNotice(outcome);
  };
  const rename = async (p) => {
    const name = await confirm({ title: `Rename ${p.name}`, input: { label: 'Name', value: p.name }, confirmLabel: 'Rename' });
    if (!name || name === p.name) return;
    setNotice(await runAction(async () => saveDataPipeline({ ...(await getDataPipeline(p.id)), name }), `Renamed to ${name}.`));
    setVersion((v) => v + 1);
  };
  const remove = async (p) => {
    const ok = await confirm({
      title: `Delete ${p.name}?`,
      message: 'The pipeline and its cached previews are deleted; datasets it built are kept.',
      confirmLabel: 'Delete', destructive: true,
    });
    if (!ok) return;
    setNotice(await runGuardedDelete((force) => deleteDataPipeline(p.id, force), confirm, `Deleted ${p.name}.`));
    setVersion((v) => v + 1);
  };
  const stop = (fn) => (e) => { e.stopPropagation(); fn(); };

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2, maxWidth: 1200 }}>
      <ToolbarActions>
        <Can action="write" what="create a data pipeline"><Button variant="contained" startIcon={<AddIcon />} onClick={create}>New data pipeline</Button></Can>
      </ToolbarActions>
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}
      {state.error && <Alert severity="error">{state.error}</Alert>}
      <Panel title="Data pipelines" bodySx={LIST_PANEL_BODY_SX}>
        {state.loading && <LinearProgress />}
        {!state.loading && state.items.length === 0 ? (
          <Typography
            variant="body2"
            sx={{
              color: "text.secondary",
              px: 2,
              pb: 1.5
            }}>
            No data pipelines yet. A data pipeline cleans, splits and augments a source into a new dataset.
          </Typography>
        ) : (
          <Table size="small" aria-label="Data pipelines">
            <TableHead>
              <TableRow>
                <TableCell>Name</TableCell>
                <TableCell>Writes dataset</TableCell>
                <TableCell align="right">Revision</TableCell>
                <TableCell>Updated</TableCell>
                <TableCell />
              </TableRow>
            </TableHead>
            <TableBody>
              {state.items.map((p) => (
                <TableRow key={p.id} hover sx={{ cursor: 'pointer' }} onClick={() => navigate(`/data-pipelines/${encodeURIComponent(p.id)}`)}>
                  <TableCell sx={{ fontWeight: 600 }}>
                    <Box component="span" sx={{ display: 'inline-flex', alignItems: 'center', gap: '8px' }}><DesignIcon name="datapipe" size={15} color="primary.main" /><RowName to={`/data-pipelines/${encodeURIComponent(p.id)}`}>{p.name}</RowName></Box>
                  </TableCell>
                  <TableCell>{p.output_dataset_name}</TableCell>
                  <TableCell align="right">{p.revision}</TableCell>
                  <TableCell sx={{ whiteSpace: 'nowrap' }}>{formatTime(p.updated_at)}</TableCell>
                  <TableCell align="right" sx={{ whiteSpace: 'nowrap' }}>
                    <Box sx={{ display: 'inline-flex', gap: 0.75 }}>
                      <Can action="write" what="rename a data pipeline"><ActionButton icon={DriveFileRenameOutline} label="Rename…" aria-label={`Rename ${p.name}`} onClick={stop(() => rename(p))}/></Can>
                      <Can action="write" what="delete a data pipeline"><ActionButton icon={DeleteOutlineOutlined} label="Delete…" color="error" aria-label={`Delete ${p.name}`} onClick={stop(() => remove(p))}/></Can>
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
