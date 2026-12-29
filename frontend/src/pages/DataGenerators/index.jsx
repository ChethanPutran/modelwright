// The project's data generators (D25 §9.3): each makes synthetic training data of one modality. A row opens its editor;
// Duplicate… and Delete… act on it in place. Data pipelines use a generator through their Generator source step.
import { useEffect, useState } from 'react';
import { Alert, Box, Button, LinearProgress, MenuItem, Table, TableBody, TableCell, TableHead, TableRow, TextField, Typography } from '@mui/material';
import { Add as AddIcon, ContentCopy, DeleteOutlineOutlined } from '@mui/icons-material';
import { Link as RouterLink, useNavigate } from 'react-router-dom';
import RowName from '../../components/ui/RowName';
import { Panel, StatusDot, ToolbarActions, useConfirm } from '../../components/ui';
import Can from '../../components/ui/Can.jsx';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { errorText, runAction, runGuardedDelete } from '../../utils/plannedAction';
import { formatAgo } from '../../utils/format';
import { createGenerator, deleteGenerator, getGenerator, listGenerators, listKinds } from './api';
import { MODALITY_LABELS } from './generatorDocument';
import NewGeneratorDialog from './NewGeneratorDialog.jsx';
import { LIST_PANEL_BODY_SX } from '../../components/ui/tableStyles';

const ACTIVE = ['running', 'queued', 'pending', 'paused'];
const POLL_MS = 5000;

function LastRun({ run }) {
  if (!run) return <Typography component="span" sx={{ fontSize: 13, color: 'text.secondary' }}>Never run</Typography>;
  const rows = run.rows_kept != null ? ` · ${run.rows_kept.toLocaleString()} rows` : '';
  return (
    <Box sx={{ display: 'inline-flex', alignItems: 'center', gap: 1, whiteSpace: { xs: 'nowrap', lg: 'normal' } }}>
      <StatusDot status={run.status} size="small" />
      <span>{`${run.status}${rows}`}</span>
      {run.ended_at && <Typography component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>{formatAgo(run.ended_at)}</Typography>}
      {run.dataset_id && (
        <RouterLink to={`/datasets/${encodeURIComponent(run.dataset_id)}`} onClick={(e) => e.stopPropagation()}>
          {`${run.dataset_name} ${run.dataset_version || ''}`.trim()}
        </RouterLink>
      )}
    </Box>
  );
}

export default function DataGenerators() {
  const navigate = useNavigate();
  const [state, setState] = useState({ loading: true, items: [], error: null });
  const [kinds, setKinds] = useState([]);
  const [modality, setModality] = useState('');
  const [creating, setCreating] = useState(false);
  const [notice, setNotice] = useState(null);
  const [version, setVersion] = useState(0); // bump to list again
  const [confirm, confirmDialog] = useConfirm();

  useEffect(() => {
    let cancelled = false;
    listKinds().then((k) => { if (!cancelled) setKinds(Array.isArray(k) ? k : []); }).catch(() => {});
    return () => { cancelled = true; };
  }, []);
  useEffect(() => {
    let cancelled = false;
    let timer = null;
    const load = () => listGenerators()
      .then((items) => {
        if (cancelled) return;
        const list = Array.isArray(items) ? items : [];
        setState({ loading: false, items: list, error: null });
        if (list.some((g) => ACTIVE.includes(g.last_run?.status))) timer = setTimeout(load, POLL_MS);
      })
      .catch((e) => { if (!cancelled) setState({ loading: false, items: [], error: errorText(e) }); });
    load();
    return () => { cancelled = true; clearTimeout(timer); };
  }, [version]);

  const pathOf = (id) => `/data-generators/${encodeURIComponent(id)}`;
  const open = (id) => navigate(pathOf(id));
  const kindName = (id) => kinds.find((k) => k.id === id)?.name || id;
  const duplicate = async (g) => {
    const name = await confirm({ title: `Duplicate ${g.name}`, input: { label: 'Name', value: `${g.name} copy` }, confirmLabel: 'Duplicate' });
    if (!name) return;
    const outcome = await runAction(async () => createGenerator(name, (await getGenerator(g.id)).document), `Created ${name}.`);
    setNotice(outcome);
    setVersion((v) => v + 1);
  };
  const remove = async (g) => {
    const ok = await confirm({
      title: `Delete ${g.name}?`,
      message: 'The generator and its previews are deleted; datasets it wrote are kept.',
      confirmLabel: 'Delete', destructive: true,
    });
    if (!ok) return;
    setNotice(await runGuardedDelete((force) => deleteGenerator(g.id, force), confirm, `Deleted ${g.name}.`));
    setVersion((v) => v + 1);
  };
  const stop = (fn) => (e) => { e.stopPropagation(); fn(); };
  const shown = state.items.filter((g) => !modality || g.modality === modality);
  const modalities = [...new Set(state.items.map((g) => g.modality).filter(Boolean))];

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2, maxWidth: 1200 }}>
      <ToolbarActions>
        {modalities.length > 1 && (
          <TextField select size="small" value={modality} onChange={(e) => setModality(e.target.value)} sx={{ minWidth: 150 }}
            slotProps={{ htmlInput: { 'aria-label': 'Modality' } }}>
            <MenuItem value="">All modalities</MenuItem>
            {modalities.map((m) => <MenuItem key={m} value={m}>{MODALITY_LABELS[m] || m}</MenuItem>)}
          </TextField>
        )}
        <Can action="write" what="create a data generator">
          <Button variant="contained" startIcon={<AddIcon />} onClick={() => setCreating(true)} disabled={kinds.length === 0}>New generator</Button>
        </Can>
      </ToolbarActions>
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}
      {state.error && <Alert severity="error">{state.error}</Alert>}
      <Panel title="Data generators" bodySx={LIST_PANEL_BODY_SX}>
        {state.loading && <LinearProgress />}
        {!state.loading && state.items.length === 0 ? (
          <Typography
            variant="body2"
            sx={{
              color: "text.secondary",
              px: 2,
              pb: 1.5
            }}>
            No data generators yet. A generator makes synthetic training data (tables, time series, images or text) from
            settings you choose, checks it with verifiers and writes it as a dataset; data pipelines can use it as a source.
          </Typography>
        ) : (
          <Table size="small" aria-label="Data generators">
            <TableHead>
              <TableRow>
                <TableCell>Name</TableCell>
                <TableCell>Modality</TableCell>
                <TableCell>Kind</TableCell>
                <TableCell align="right">Revision</TableCell>
                <TableCell>Last run</TableCell>
                <TableCell />
              </TableRow>
            </TableHead>
            <TableBody>
              {shown.map((g) => (
                <TableRow key={g.id} hover sx={{ cursor: 'pointer' }} onClick={() => open(g.id)}>
                  <TableCell sx={{ fontWeight: 600 }}><RowName to={pathOf(g.id)}>{g.name}</RowName></TableCell>
                  <TableCell>{MODALITY_LABELS[g.modality] || g.modality}</TableCell>
                  <TableCell>{kindName(g.kind)}</TableCell>
                  <TableCell align="right">{`r${g.revision}`}</TableCell>
                  <TableCell sx={{ minWidth: { xs: 150, lg: 0 } }}><LastRun run={g.last_run} /></TableCell>
                  <TableCell align="right" sx={{ whiteSpace: 'nowrap' }}>
                    <Box sx={{ display: 'inline-flex', gap: 0.75 }}>
                      <Can action="write" what="duplicate a data generator"><ActionButton icon={ContentCopy} label="Duplicate…" aria-label={`Duplicate ${g.name}`} onClick={stop(() => duplicate(g))} /></Can>
                      <Can action="write" what="delete a data generator"><ActionButton icon={DeleteOutlineOutlined} label="Delete…" color="error" aria-label={`Delete ${g.name}`} onClick={stop(() => remove(g))} /></Can>
                    </Box>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Panel>
      {creating && (
        <NewGeneratorDialog kinds={kinds} existingNames={state.items.map((g) => g.name)} onClose={() => setCreating(false)}
          onCreated={(g) => { setCreating(false); navigate(`/data-generators/${encodeURIComponent(g.id)}`); }} />
      )}
      {confirmDialog}
    </Box>
  );
}
