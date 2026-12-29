// The Workers editor of a node (D23 §12.3): its compute units, each with its GPUs, share of a shared GPU, pools, limits,
// rate and the projects it is reserved for (D23 §8.6; none = any project). Problems are shown as the plan is edited
// (workersModel.planProblems, the backend's rules) and again from the backend on save (PUT /compute/nodes/{id}/units).
// The node's agent applies a saved plan within seconds: new units start, removed or changed ones finish their step first.
import { useState } from 'react';
import {
  Alert, Box, Button, Checkbox, Dialog, DialogActions, DialogContent, DialogTitle, FormControlLabel, IconButton,
  InputLabel, FormControl, MenuItem, Select, Table, TableBody, TableCell, TableHead, TableRow, TextField, Tooltip, Typography,
} from '@mui/material';
import { DeleteOutlineOutlined } from '@mui/icons-material';
import { compactTableSx } from '../../components/ui';
import { errorText } from '../../utils/plannedAction';
import { POOLS, autoLayout, editableUnit, nextName, planProblems, unitSpecs } from './workersModel';
import { editNode, getProjects, getRuntimes, setUnits } from './api';
import { useApiData } from '../../hooks/useApiData';

const numberSx = { width: 72 };

export default function WorkersEditor({ node, onClose, onSaved }) {
  const [units, setUnitsState] = useState(() => node.units.map(editableUnit));
  const [sharing, setSharing] = useState(Boolean(node.allow_gpu_sharing));
  const [busy, setBusy] = useState(false);
  const [serverProblems, setServerProblems] = useState(null);
  const { data: projects } = useApiData(getProjects);
  const { data: runtimes } = useApiData(getRuntimes);
  const [runtime, setRuntime] = useState(node.runtime || 'auto');
  const projectName = (id) => (projects || []).find((p) => p.id === id)?.name || id;
  const plan = { ...node, allow_gpu_sharing: sharing };
  const problems = planProblems(plan, units);

  const change = (i, patch) => setUnitsState((all) => all.map((u, j) => (j === i ? { ...u, ...patch } : u)));
  const toggle = (list, value) => (list.includes(value) ? list.filter((v) => v !== value) : [...list, value]);

  const save = async () => {
    setBusy(true);
    setServerProblems(null);
    try {
      if (sharing !== Boolean(node.allow_gpu_sharing) && sharing) await editNode(node.id, { allow_gpu_sharing: true });
      if (runtime !== (node.runtime || 'auto')) await editNode(node.id, { runtime });
      await setUnits(node.id, unitSpecs(units));
      if (sharing !== Boolean(node.allow_gpu_sharing) && !sharing) await editNode(node.id, { allow_gpu_sharing: false });
      onSaved(`Saved the workers of ${node.name}; its agent applies them within seconds.`);
    } catch (err) {
      setServerProblems(err?.detail?.problems || [errorText(err)]);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open onClose={onClose} maxWidth="lg" fullWidth>
      <DialogTitle>{`Workers of ${node.name}`}</DialogTitle>
      <DialogContent>
        <Typography variant="body2" sx={{ mb: 1 }}>
          Each worker is one process with the GPUs ticked for it, so a crash or out-of-memory error in one does not stop the
          others. Leave all GPUs unticked for a CPU worker. Pools say which steps it takes; none means GPU steps for a GPU
          worker and CPU steps otherwise.
        </Typography>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 2, flexWrap: 'wrap', mb: 1 }}>
          <FormControl size="small" sx={{ minWidth: 220 }}>
            <InputLabel id="node-runtime">Runtime</InputLabel>
            <Select labelId="node-runtime" label="Runtime" value={runtime} onChange={(e) => setRuntime(e.target.value)}>
              {(runtimes || [{ id: 'auto', label: 'Automatic', available: true }]).map((r) => (
                <MenuItem key={r.id} value={r.id} disabled={!r.available} sx={{ whiteSpace: 'normal' }}>{r.available ? r.label : `${r.label} · ${r.reason}`}</MenuItem>
              ))}
            </Select>
          </FormControl>
          <Typography sx={{ fontSize: 12, color: 'text.secondary', flex: 1, minWidth: 240 }}>
            {(runtimes || []).find((r) => r.id === runtime)?.reason || ''}
            {node.runtime_resolved ? ` Now: ${node.runtime_resolved}.` : ''}
          </Typography>
        </Box>
        <FormControlLabel
          control={<Checkbox size="small" checked={sharing} onChange={(e) => setSharing(e.target.checked)} />}
          label="Allow workers to share a GPU (each with a share of its memory; weaker isolation)"
        />
        <Table size="small" aria-label="Workers" sx={{ ...compactTableSx, mt: 1 }}>
          <TableHead>
            <TableRow>
              <TableCell>Name</TableCell>
              <TableCell>GPUs</TableCell>
              {sharing && <TableCell>GPU share</TableCell>}
              <TableCell>Pools</TableCell>
              <TableCell>CPU cores</TableCell>
              <TableCell>Memory GB</TableCell>
              <TableCell>Rate / h</TableCell>
              <TableCell>Projects</TableCell>
              <TableCell>Environment</TableCell>
              <TableCell>Running</TableCell>
              <TableCell />
            </TableRow>
          </TableHead>
          <TableBody>
            {units.map((u, i) => (
              <TableRow key={i}>
                <TableCell>
                  <TextField size="small" value={u.name} onChange={(e) => change(i, { name: e.target.value })} sx={{ width: 110 }} slotProps={{
                    htmlInput: { 'aria-label': 'Worker name' }
                  }} />
                </TableCell>
                <TableCell>
                  {node.gpus.length ? node.gpus.map((g) => (
                    <Tooltip key={g.index} title={`GPU ${g.index}${g.name ? ` · ${g.name}` : ''}`}>
                      <Checkbox
                        size="small" checked={u.gpus.includes(g.index)} onChange={() => change(i, { gpus: toggle(u.gpus, g.index) })}
                        slotProps={{
                          input: { 'aria-label': `${u.name} uses GPU ${g.index}` }
                        }}
                      />
                    </Tooltip>
                  )) : <Typography component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>no GPUs reported</Typography>}
                </TableCell>
                {sharing && (
                  <TableCell>
                    <TextField size="small" type="number" value={u.gpu_memory_fraction ?? ''} placeholder="1" onChange={(e) => change(i, { gpu_memory_fraction: e.target.value })}
                      sx={numberSx} slotProps={{
                      htmlInput: { min: 0.05, max: 1, step: 0.05, 'aria-label': 'GPU share' }
                    }} />
                  </TableCell>
                )}
                <TableCell sx={{ whiteSpace: 'nowrap' }}>
                  {POOLS.map((p) => (
                    <FormControlLabel key={p} sx={{ mr: 0.5 }} label={<Box component="span" sx={{ fontSize: 12 }}>{p}</Box>}
                      control={<Checkbox size="small" checked={u.pools.includes(p)} onChange={() => change(i, { pools: toggle(u.pools, p) })} />} />
                  ))}
                </TableCell>
                {['cpu_cores', 'memory_gb', 'rate'].map((key) => (
                  <TableCell key={key}>
                    <TextField size="small" type="number" value={u[key] ?? ''} onChange={(e) => change(i, { [key]: e.target.value })}
                      sx={numberSx} slotProps={{
                      htmlInput: { min: 0, 'aria-label': key }
                    }} />
                  </TableCell>
                ))}
                <TableCell>
                  <Select size="small" multiple displayEmpty value={u.project_ids} sx={{ minWidth: 110, fontSize: 12 }}
                    inputProps={{ 'aria-label': `${u.name} projects` }}
                    renderValue={(ids) => (ids.length ? ids.map(projectName).join(', ') : 'Any project')}
                    onChange={(e) => change(i, { project_ids: e.target.value })}>
                    {(projects || []).map((p) => <MenuItem key={p.id} value={p.id} sx={{ fontSize: 13 }}>{p.name || p.id}</MenuItem>)}
                  </Select>
                </TableCell>
                <TableCell>
                  <TextField size="small" value={u.environment} placeholder="base" onChange={(e) => change(i, { environment: e.target.value })}
                    sx={{ width: 90 }} slotProps={{
                    htmlInput: { 'aria-label': `${u.name} environment` }
                  }} />
                </TableCell>
                <TableCell>
                  <Checkbox size="small" checked={u.desired === 'running'} onChange={(e) => change(i, { desired: e.target.checked ? 'running' : 'stopped' })}
                    slotProps={{
                      input: { 'aria-label': `${u.name} running` }
                    }} />
                </TableCell>
                <TableCell>
                  <IconButton size="small" aria-label={`Remove ${u.name}`} onClick={() => setUnitsState((all) => all.filter((_, j) => j !== i))}>
                    <DeleteOutlineOutlined fontSize="small" />
                  </IconButton>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
        <Box sx={{ display: 'flex', gap: 1, mt: 1 }}>
          <Button size="small" onClick={() => setUnitsState((all) => [...all, editableUnit({ name: nextName(all), pools: [] })])}>Add worker</Button>
          <Button size="small" onClick={() => setUnitsState(autoLayout(node.gpus))}>Auto layout (one per GPU)</Button>
        </Box>
        {(serverProblems || problems).length > 0 && (
          <Alert severity={serverProblems ? 'error' : 'warning'} sx={{ mt: 1.5 }}>
            {(serverProblems || problems).map((p) => <div key={p}>{p}</div>)}
          </Alert>
        )}
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Cancel</Button>
        <Button variant="contained" disabled={busy || problems.length > 0} onClick={save}>Save workers</Button>
      </DialogActions>
    </Dialog>
  );
}
