// Provision a GPU machine (POST /compute/cloud/machines): over SSH, or created at a provider (Lambda, RunPod); its worker joins
// the shared queue. Lists the machines it started and stops their workers. Targets come from GET /compute/cloud/targets.
import { useState } from 'react';
import {
  Alert, Button, Dialog, DialogActions, DialogContent, DialogTitle, MenuItem, Stack, Table, TableBody, TableCell,
  TableHead, TableRow, TextField, Typography,
} from '@mui/material';
import { Panel, StatusDot, compactTableSx, smallButtonSx, statusLabel, useConfirm } from '../../components/ui';
import Can from '../../components/ui/Can.jsx';
import { useApiData } from '../../hooks/useApiData';
import { errorText, runAction } from '../../utils/plannedAction';
import { formatTime } from '../../utils/format';
import { getCloudTargets, listCloudMachines, provisionCloudMachine, terminateCloudMachine } from './api';

const EMPTY = { gpu_count: 1, gpu_hour_rate: 0, label: '' };

export default function CloudMachines({ onChanged, onMessage }) {
  const targets = useApiData(getCloudTargets);
  const machines = useApiData(listCloudMachines);
  const [open, setOpen] = useState(false);
  const [provider, setProvider] = useState('');
  const [form, setForm] = useState(EMPTY);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState(null);
  const [confirm, confirmDialog] = useConfirm();

  const list = targets.data || [];
  const chosen = list.find((t) => t.id === (provider || list.find((x) => x.state === 'available')?.id));
  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }));
  // The target's own fields (host and user over SSH, instance type and region at a provider) come from the backend.
  const fields = chosen?.fields || [];
  const text = (key) => String(form[key] ?? '').trim();
  const valid = chosen?.state === 'available' && fields.every((f) => !f.required || text(f.key))
    && Number(form.gpu_count) >= 1 && Number(form.gpu_hour_rate) >= 0;
  const where = text('host') || text('instance_type') || chosen?.label;

  const submit = async () => {
    setBusy(true);
    setProblem(null);
    try {
      await provisionCloudMachine({
        provider: chosen.id,
        ...Object.fromEntries(fields.map((f) => [f.key, text(f.key)])),
        gpu_count: Number(form.gpu_count),
        gpu_hour_rate: Number(form.gpu_hour_rate),
        label: form.label.trim(),
      });
      setOpen(false);
      setForm(EMPTY);
      onMessage({ severity: 'success', text: `Started a worker on ${where}. It appears under Machines once it reports.` });
      machines.reload();
      onChanged();
    } catch (err) {
      setProblem(errorText(err));
    } finally {
      setBusy(false);
    }
  };

  const terminate = async (m) => {
    const ok = await confirm({
      title: `Stop the worker on ${m.label || m.host}?`,
      message: m.provider === 'ssh'
        ? 'The worker process is stopped over SSH. Its price still applies to the steps it already ran.'
        : `The ${m.provider} machine is deleted (its step is queued again). Its price still applies to the steps it already ran.`,
      confirmLabel: 'Stop worker', destructive: true,
    });
    if (!ok) return;
    onMessage(await runAction(() => terminateCloudMachine(m.id), `Stopped the worker on ${m.label || m.host}.`));
    machines.reload();
    onChanged();
  };

  return (
    <Panel
      variant="card"
      title="Provisioned GPU machines"
      actions={<Can action="write" platform what="provision a machine"><Button size="small" variant="outlined" onClick={() => setOpen(true)}>Provision…</Button></Can>}
      sx={{ pb: '6px' }}
    >
      {machines.error && <Alert severity="error" sx={{ mx: 2, mb: 1.5 }}>Could not list provisioned machines: {machines.error}</Alert>}
      {!machines.error && !(machines.data || []).length && (
        <Typography
          variant="body2"
          sx={{
            color: "text.secondary",
            px: 2,
            pb: 1.5
          }}>
          No machines started by the platform yet. Provision… starts a worker on a GPU machine over SSH or at a cloud provider.
        </Typography>
      )}
      {(machines.data || []).length > 0 && (
        <Table size="small" aria-label="Provisioned GPU machines" sx={compactTableSx}>
          <TableHead>
            <TableRow>
              <TableCell>Machine</TableCell><TableCell>Host</TableCell><TableCell>Target</TableCell><TableCell>GPUs</TableCell>
              <TableCell sx={{ minWidth: { xs: 110, lg: 0 } }}>Rate / GPU-hour</TableCell><TableCell>Status</TableCell><TableCell>Started</TableCell><TableCell align="right" />
            </TableRow>
          </TableHead>
          <TableBody>
            {machines.data.map((m) => (
              <TableRow key={m.id}>
                <TableCell sx={{ fontWeight: 600 }}>{m.label || m.machine_id}</TableCell>
                <TableCell>{m.host}</TableCell>
                <TableCell>{m.provider}</TableCell>
                <TableCell>{m.gpu_count}</TableCell>
                <TableCell>{m.gpu_hour_rate}</TableCell>
                <TableCell><StatusDot status={m.status === 'running' ? 'healthy' : 'cancelled'} label={statusLabel(m.status)} variant="inline" /></TableCell>
                <TableCell>{formatTime(m.created_at)}</TableCell>
                <TableCell align="right">
                  {m.status === 'running' && (
                    <Can action="write" platform what="stop a provisioned machine">
                      <Button size="small" variant="outlined" sx={{ ...smallButtonSx, color: 'error.main' }}
                              aria-label={`Stop the worker on ${m.label || m.host}`} onClick={() => terminate(m)}>Stop…</Button>
                    </Can>
                  )}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}

      <Dialog open={open} onClose={() => !busy && setOpen(false)} maxWidth="sm" fullWidth>
        <DialogTitle>Provision a GPU machine</DialogTitle>
        <DialogContent>
          <Stack spacing={2} sx={{ mt: 1 }}>
            {targets.error && <Alert severity="error">Could not load targets: {targets.error}</Alert>}
            <TextField select label="Target" size="small" value={chosen?.id || ''} onChange={(e) => setProvider(e.target.value)}
                       helperText={chosen?.state === 'unavailable' ? chosen.reason : undefined} error={chosen?.state === 'unavailable'}>
              {list.map((t) => (
                <MenuItem key={t.id} value={t.id} disabled={t.state !== 'available'} sx={{ whiteSpace: 'normal' }}>
                  {t.label}{t.state === 'coming_soon' ? ' · coming soon' : t.state === 'unavailable' ? ` · ${t.reason || 'not set up'}` : ''}
                </MenuItem>
              ))}
            </TextField>
            {chosen?.state === 'unavailable' && chosen.required_settings.length > 0 && (
              <Alert severity="info">Set {chosen.required_settings.join(', ')} in backend/.env and restart the API.</Alert>
            )}
            {fields.map((f) => (
              <TextField key={f.key} label={f.label} size="small" required={f.required} value={form[f.key] ?? ''}
                         onChange={set(f.key)} placeholder={f.placeholder} helperText={f.helperText} />
            ))}
            <Stack direction="row" spacing={2}>
              <TextField label="GPUs" size="small" type="number" value={form.gpu_count} onChange={set('gpu_count')}
                         slotProps={{ htmlInput: { min: 1, max: 64 } }} sx={{ flex: 1 }} />
              <TextField label="Price per GPU-hour" size="small" type="number" value={form.gpu_hour_rate} onChange={set('gpu_hour_rate')}
                         slotProps={{ htmlInput: { min: 0, step: 0.01 } }} sx={{ flex: 1 }} />
            </Stack>
            <TextField label="Label" size="small" value={form.label} onChange={set('label')} slotProps={{ htmlInput: { maxLength: 80 } }} />
            {problem && <Alert severity="error">{problem}</Alert>}
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setOpen(false)} disabled={busy}>Cancel</Button>
          <Button variant="contained" onClick={submit} disabled={!valid || busy}>{busy ? 'Starting…' : 'Start worker'}</Button>
        </DialogActions>
      </Dialog>
      {confirmDialog}
    </Panel>
  );
}
