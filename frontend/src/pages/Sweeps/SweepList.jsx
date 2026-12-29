// The project's sweeps; opening one shows its trials. New Sweep… starts one on a recipe from the backend's form;
// Delete… removes an ended sweep with its trials.
import { useMemo, useState } from 'react';
import { Alert, Box, Button, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Add as AddIcon } from '@mui/icons-material';
import { useLocation, useNavigate } from 'react-router-dom';
import RowName from '../../components/ui/RowName';
import { FormDialog, Panel, StatusDot, ToolbarActions, useConfirm } from '../../components/ui';
import useApiData from '../../hooks/useApiData';
import { formatTime } from '../../utils/format';
import { runAction } from '../../utils/plannedAction';
import { createSweep, deleteSweep, getSweepCreateForm, getSweepRenameForm, listSweeps, renameSweep } from './api';
import { STRATEGY, objectiveText, sweepBody } from './format';
import Can from '../../components/ui/Can.jsx';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined, DriveFileRenameOutline } from '@mui/icons-material';
import { LIST_PANEL_BODY_SX } from '../../components/ui/tableStyles';

const ENDED = ['completed', 'stopped', 'failed'];

export default function SweepList() {
  const navigate = useNavigate();
  const sweeps = useApiData(listSweeps);
  const [opened, setCreating] = useState(false);
  // The guided project opens the New sweep form filled in: its values come with the navigation.
  const prefill = useLocation().state?.create;
  const creating = opened || Boolean(prefill);
  const closeForm = () => { setCreating(false); if (prefill) navigate('/sweeps', { replace: true }); };
  const [renaming, setRenaming] = useState(null);
  const renameInitial = useMemo(() => (renaming ? { name: renaming.name } : undefined), [renaming]);
  const [notice, setNotice] = useState(null);
  const [confirm, confirmDialog] = useConfirm();
  const pathOf = (id) => `/sweeps/${encodeURIComponent(id)}`;
  const open = (id) => navigate(pathOf(id));
  const remove = async (e, s) => {
    e.stopPropagation();
    const ok = await confirm({
      title: `Delete ${s.name}?`,
      message: 'The sweep and its trial records are deleted. Runs its trials started keep their results.',
      confirmLabel: 'Delete', destructive: true,
    });
    if (!ok) return;
    setNotice(await runAction(() => deleteSweep(s.id), `Deleted ${s.name}.`));
    sweeps.reload();
  };
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2, maxWidth: 1280 }}>
      <ToolbarActions>
        <Can action="write" what="create a sweep"><Button variant="contained" startIcon={<AddIcon />} onClick={() => setCreating(true)}>New Sweep…</Button></Can>
      </ToolbarActions>
      {sweeps.loading && <LinearProgress />}
      {sweeps.error && <Alert severity="error">{sweeps.error}</Alert>}
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}
      <Panel title="Sweeps" bodySx={LIST_PANEL_BODY_SX}>
        {sweeps.data?.length === 0 ? (
          <Typography
            variant="body2"
            sx={{
              color: "text.secondary",
              px: 2,
              pb: 1.5
            }}>No sweeps yet.</Typography>
        ) : (
          <Table size="small" aria-label="Sweeps">
            <TableHead>
              <TableRow>
                <TableCell>Sweep</TableCell>
                <TableCell>Status</TableCell>
                <TableCell>Strategy</TableCell>
                <TableCell align="right">Trials</TableCell>
                <TableCell align="right">Best</TableCell>
                <TableCell>Created</TableCell>
                <TableCell />
              </TableRow>
            </TableHead>
            <TableBody>
              {(sweeps.data || []).map((s) => (
                <TableRow key={s.id} hover sx={{ cursor: 'pointer' }} onClick={() => open(s.id)}>
                  <TableCell sx={{ fontWeight: 600 }}><RowName to={pathOf(s.id)}>{s.name}</RowName></TableCell>
                  <TableCell><StatusDot status={s.status} /></TableCell>
                  <TableCell>{STRATEGY[s.strategy] || s.strategy}</TableCell>
                  <TableCell align="right">{s.trials_completed + s.trials_pruned + s.trials_failed} / {s.max_trials}</TableCell>
                  <TableCell align="right">{s.best ? `${objectiveText(s.best.value)} ${s.objective.label}` : '—'}</TableCell>
                  <TableCell>{formatTime(s.created_at)}</TableCell>
                  <TableCell align="right">
                    <Can action="write" what="rename a sweep"><ActionButton icon={DriveFileRenameOutline} label="Rename…" sx={{ mr: 0.5 }} aria-label={`Rename ${s.name}`}
                      onClick={(e) => { e.stopPropagation(); setRenaming(s); }}/></Can>
                    {ENDED.includes(s.status) && (
                      <Can action="write" what="delete a sweep"><ActionButton icon={DeleteOutlineOutlined} label="Delete…" color="error" aria-label={`Delete ${s.name}`}
                        onClick={(e) => remove(e, s)}/></Can>
                    )}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Panel>
      {creating && (
        <FormDialog title="New sweep" submitLabel="Start Sweep" loadForm={getSweepCreateForm} onSubmit={createSweep} prepare={sweepBody} initial={prefill}
          onClose={closeForm} onDone={(created) => { setCreating(false); open(created.id); }} />
      )}
      {renaming && (
        <FormDialog title={`Rename ${renaming.name}`} submitLabel="Rename" loadForm={getSweepRenameForm} initial={renameInitial}
          onSubmit={(body) => renameSweep(renaming.id, body)}
          onClose={() => setRenaming(null)} onDone={(r) => { setRenaming(null); setNotice({ severity: 'success', text: `Renamed to ${r.name}.` }); sweeps.reload(); }} />
      )}
      {confirmDialog}
    </Box>
  );
}
