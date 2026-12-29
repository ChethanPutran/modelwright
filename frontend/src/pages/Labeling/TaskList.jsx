// The project's labeling tasks; opening one goes to its labeling workspace. New Labeling Task… creates one from the
// backend's form; Delete… removes one with its items and annotations.
import { useMemo, useState } from 'react';
import { Alert, Box, Button, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Add as AddIcon } from '@mui/icons-material';
import { useNavigate } from 'react-router-dom';
import RowName from '../../components/ui/RowName';
import { FormDialog, Panel, ToolbarActions, useConfirm } from '../../components/ui';
import MeterRow from '../../components/ui/MeterRow';
import useApiData from '../../hooks/useApiData';
import { formatTime } from '../../utils/format';
import { runAction } from '../../utils/plannedAction';
import { listDatasets } from '../Datasets/api';
import { createTask, deleteTask, getTaskCreateForm, getTaskEditForm, listTasks, updateTask } from './api';
import Can from '../../components/ui/Can.jsx';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined, EditOutlined } from '@mui/icons-material';
import { LIST_PANEL_BODY_SX } from '../../components/ui/tableStyles';

export default function TaskList() {
  const navigate = useNavigate();
  const tasks = useApiData(listTasks);
  const datasets = useApiData(listDatasets);
  // A dataset deleted since the task was made has no name any more: its id stands in.
  const datasetName = (id) => (datasets.data || []).find((d) => d.id === id)?.name || id;
  const [creating, setCreating] = useState(false);
  const [editing, setEditing] = useState(null);
  const editInitial = useMemo(
    () => (editing ? { name: editing.name, task_label: editing.task_label, classes: editing.classes.map((c) => c.name) } : undefined),
    [editing],
  );
  const [notice, setNotice] = useState(null);
  const [confirm, confirmDialog] = useConfirm();
  const pathOf = (id) => `/labeling/${encodeURIComponent(id)}`;
  const open = (id) => navigate(pathOf(id));
  const remove = async (e, t) => {
    e.stopPropagation();
    const ok = await confirm({
      title: `Delete ${t.name}?`,
      message: 'The task, its queue and every annotation in it are deleted. Dataset versions saved from it are kept.',
      confirmLabel: 'Delete', destructive: true,
    });
    if (!ok) return;
    setNotice(await runAction(() => deleteTask(t.id), `Deleted ${t.name}.`));
    tasks.reload();
  };
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2, maxWidth: 1280 }}>
      <ToolbarActions>
        <Can action="write" what="create a labeling task"><Button variant="contained" startIcon={<AddIcon />} onClick={() => setCreating(true)}>New Labeling Task…</Button></Can>
      </ToolbarActions>
      {tasks.loading && <LinearProgress />}
      {tasks.error && <Alert severity="error">{tasks.error}</Alert>}
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}
      <Panel title="Labeling tasks" bodySx={LIST_PANEL_BODY_SX}>
        {tasks.data?.length === 0 ? (
          <Typography
            variant="body2"
            sx={{
              color: "text.secondary",
              px: 2,
              pb: 1.5
            }}>No labeling tasks in this project.</Typography>
        ) : (
          <Table size="small" aria-label="Labeling tasks">
            <TableHead>
              <TableRow>
                <TableCell>Task</TableCell>
                <TableCell>Dataset</TableCell>
                <TableCell sx={{ width: 220 }}>Progress</TableCell>
                <TableCell>Labelers</TableCell>
                <TableCell align="right">Agreement</TableCell>
                <TableCell align="right">Disagreements</TableCell>
                <TableCell>Created</TableCell>
                <TableCell />
              </TableRow>
            </TableHead>
            <TableBody>
              {(tasks.data || []).map((t) => (
                <TableRow key={t.id} hover sx={{ cursor: 'pointer' }} onClick={() => open(t.id)}>
                  <TableCell><Typography sx={{ fontSize: 13, fontWeight: 600 }}><RowName to={pathOf(t.id)}>{t.name}</RowName></Typography><Typography variant="caption" sx={{
                    color: "text.secondary"
                  }}>{t.task_label}</Typography></TableCell>
                  <TableCell>{datasetName(t.dataset_id)} · {t.dataset_version}</TableCell>
                  <TableCell><MeterRow label={null} value={t.labelled / (t.total || 1)} text={`${t.labelled.toLocaleString()} / ${t.total.toLocaleString()}`} /></TableCell>
                  <TableCell>{t.labelers.map((l) => l.name).join(', ')}</TableCell>
                  <TableCell align="right">{t.agreement ? t.agreement.value.toFixed(2) : '—'}</TableCell>
                  <TableCell align="right">{t.disagreements}</TableCell>
                  <TableCell>{formatTime(t.created_at)}</TableCell>
                  <TableCell align="right">
                    <Can action="write" what="edit a labeling task"><ActionButton icon={EditOutlined} label="Edit…" sx={{ mr: 0.5 }} aria-label={`Edit ${t.name}`}
                      onClick={(e) => { e.stopPropagation(); setEditing(t); }}/></Can>
                    <Can action="write" what="delete a labeling task"><ActionButton icon={DeleteOutlineOutlined} label="Delete…" color="error" aria-label={`Delete ${t.name}`}
                      onClick={(e) => remove(e, t)}/></Can>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Panel>
      {creating && (
        <FormDialog title="New labeling task" loadForm={getTaskCreateForm} onSubmit={createTask}
          onClose={() => setCreating(false)} onDone={(created) => { setCreating(false); open(created.id); }} />
      )}
      {editing && (
        <FormDialog title={`Edit ${editing.name}`} submitLabel="Save" loadForm={getTaskEditForm} initial={editInitial}
          onSubmit={(body) => updateTask(editing.id, body)}
          onClose={() => setEditing(null)} onDone={() => { setEditing(null); setNotice({ severity: 'success', text: 'Task saved.' }); tasks.reload(); }} />
      )}
      {confirmDialog}
    </Box>
  );
}
