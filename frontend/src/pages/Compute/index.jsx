// Compute (d21 "Compute"): the machines that run steps, 24 h utilisation, this month's cost by project and the
// cross-project job queue. Admin only.
import { useState } from 'react';
import {
  Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, LinearProgress, Typography,
} from '@mui/material';
import { useTheme } from '@mui/material/styles';
import { PageHeading, Panel, designPageSx, useConfirm } from '../../components/ui';
import WorkspaceSettingsPane from '../../components/WorkspaceSettingsPane';
import CodeBlock from '../../components/ui/CodeBlock';
import HorizontalBars from '../../components/ui/HorizontalBars';
import LineChart from '../../components/ui/LineChart';
import { seriesColor } from '../../components/ui/seriesColor';
import { useApiData } from '../../hooks/useApiData';
import { runAction } from '../../utils/plannedAction';
import { formatTime } from '../../utils/format';
import {
  getBackends, getCosts, getMachines, getQueue, getUtilization, listRegistrations, registerMachine, removeMachine, renameMachine, revokeRegistration,
} from './api';
import CloudMachines from './CloudMachines';
import MachinesTable from './MachinesTable';
import NodesPanel from './NodesPanel';
import QueueTable from './QueueTable';
import RegistrationsTable from './RegistrationsTable';
import Can from '../../components/ui/Can.jsx';

const money = (amount, currency) => new Intl.NumberFormat(undefined, { style: 'currency', currency, maximumFractionDigits: 0 }).format(amount);

const loadAll = async () => {
  const [backends, machines, utilization, costs, queue] = await Promise.all([
    getBackends(), getMachines(), getUtilization('gpu', 24), getCosts(), getQueue(),
  ]);
  return { backends, machines, utilization, costs, queue };
};

// Time labels every six hours from the first sample, and "now" at the last one.
const sixHourTicks = (series) => {
  const times = series.flatMap((s) => s.points.map((p) => new Date(p.t).getTime()));
  if (!times.length) return undefined;
  const t0 = Math.min(...times);
  const t1 = Math.max(...times);
  const ticks = [];
  for (let t = t0; t < t1 - 3 * 3600000; t += 6 * 3600000) {
    ticks.push({ t, label: new Date(t).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' }) });
  }
  return [...ticks, { t: t1, label: 'now' }];
};

export default function Compute() {
  const theme = useTheme();
  const { data, error, loading, reload } = useApiData(loadAll);
  const registrations = useApiData(listRegistrations);
  const [message, setMessage] = useState(null);
  const [registration, setRegistration] = useState(null);
  const [confirm, confirmDialog] = useConfirm();

  const register = async () => {
    const result = await runAction(registerMachine, 'Run the command on the new machine.');
    if (result.data) setRegistration(result.data);
    else setMessage(result);
    registrations.reload();
  };
  const revoke = async (r) => {
    const ok = await confirm({
      title: r.machine_id ? `Revoke ${r.machine_id}?` : 'Revoke this join token?',
      message: r.machine_id
        ? 'The machine can no longer join with this token; with COMPUTE_REQUIRE_REGISTRATION its results are refused from now on.'
        : 'Nobody can join with this token any more.',
      confirmLabel: 'Revoke', destructive: true,
    });
    if (!ok) return;
    setMessage(await runAction(() => revokeRegistration(r.id), r.machine_id ? `Revoked ${r.machine_id}.` : 'Join token revoked.'));
    registrations.reload();
  };

  const rename = async (m) => {
    const name = await confirm({ title: `Rename ${m.id}`, input: { label: 'Name', value: m.name }, confirmLabel: 'Rename' });
    if (!name || name === m.name) return;
    setMessage(await runAction(() => renameMachine(m.id, name), `Renamed to ${name}.`));
    reload();
  };
  const remove = async (m) => {
    const ok = await confirm({
      title: `Remove ${m.name}?`,
      message: 'The machine stopped reporting and is forgotten, and its registration is revoked. Its past runs are kept. '
        + 'To bring it back, register it again.',
      confirmLabel: 'Remove', destructive: true,
    });
    if (!ok) return;
    setMessage(await runAction(() => removeMachine(m.id), `Removed ${m.name}.`));
    reload();
    registrations.reload();
  };

  if (loading) return <><WorkspaceSettingsPane active="compute" /><LinearProgress /></>;
  if (error) return <><WorkspaceSettingsPane active="compute" /><Alert severity="error">Could not load compute: {error}</Alert></>;

  const { backends, machines, utilization, costs, queue } = data;
  const active = backends.find((b) => b.state === 'active');
  const planned = backends.filter((b) => b.state === 'coming_soon');
  const online = machines.filter((m) => m.status === 'online').length;
  const lost = machines.length - online;
  const top = Math.max(...costs.by_project.map((c) => c.amount), 1);

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '12px', minWidth: 0, ...designPageSx(14, 18) }}>
      <WorkspaceSettingsPane active="compute" />
      <PageHeading
        title="Compute"
        subtitle={[active?.label, `${online} ${online === 1 ? 'machine' : 'machines'} online`, lost ? `${lost} lost` : null].filter(Boolean).join(' · ')}
      >
        {planned.map((b) => (
          <Typography key={b.id} sx={{ fontSize: 11, color: 'text.secondary' }} title={b.description} noWrap>
            {`${b.label} backend · coming soon`}
          </Typography>
        ))}
        <Can action="write" platform what="register a machine"><Button variant="contained" onClick={register}>Register Machine…</Button></Can>
      </PageHeading>

      {message && <Alert severity={message.severity} onClose={() => setMessage(null)}>{message.text}</Alert>}

      <Panel variant="card" title="Machines" sx={{ pb: '6px' }}>
        <MachinesTable machines={machines} onRename={rename} onRemove={remove} />
      </Panel>

      <NodesPanel onMessage={setMessage} onRegister={register} />

      <Box sx={{ display: 'grid', gap: '12px', gridTemplateColumns: { xs: '1fr', md: 'minmax(0, 1.3fr) minmax(0, 1fr)' } }}>
        <Panel
          variant="card"
          title="GPU utilisation, 24 h"
          actions={<Box sx={{ display: 'flex', gap: '12px', ml: '4px' }}>{utilization.map((s, i) => (
            <Box key={s.machine_id} component="span" sx={{ fontSize: 11 }}>
              <Box component="span" sx={{ display: 'inline-block', width: 7, height: 7, borderRadius: '50%', mr: '5px', verticalAlign: '1px', bgcolor: seriesColor(theme, i, 'design') }} />
              {s.name}
            </Box>
          ))}</Box>}
        >
          {utilization.length ? (
            <LineChart
              ariaLabel="GPU utilisation over 24 hours per machine"
              legend={false} palette="design" look="design" xTicks={sixHourTicks(utilization)}
              series={utilization.map((s) => ({ key: s.machine_id, label: s.name, points: s.points }))}
            />
          ) : (
            <Typography sx={{ fontSize: 12, color: 'text.secondary', p: 1 }}>
              No GPU samples in the last 24 hours: no machine reported a GPU.
            </Typography>
          )}
        </Panel>
        <Panel
          variant="card"
          title="Cost this month by project"
          actions={(
            <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>
              {`${money(costs.total, costs.currency)}${costs.budget ? ` of ${money(costs.budget, costs.currency)}` : ''}`}
            </Typography>
          )}
        >
          <HorizontalBars
            ariaLabel="Compute cost this month by project"
            max={top}
            gap="10px"
            items={costs.by_project.map((c) => ({
              key: c.project_id,
              label: c.project_name,
              value: c.amount,
              display: money(c.amount, costs.currency),
              tip: `${c.project_name}: ${money(c.amount, costs.currency)} · ${c.gpu_hours} GPU hours`,
            }))}
          />
          <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>{costs.basis}</Typography>
        </Panel>
      </Box>

      <CloudMachines onChanged={reload} onMessage={setMessage} />

      <Panel variant="card" title="Machine registrations" sx={{ pb: '6px' }}>
        {registrations.error
          ? <Alert severity="error" sx={{ mx: 2, mb: 1.5 }}>Could not list registrations: {registrations.error}</Alert>
          : <RegistrationsTable registrations={registrations.data || []} onRevoke={revoke} />}
      </Panel>

      <Panel
        variant="card"
        title="Job queue"
        actions={<Typography sx={{ fontSize: 11, color: 'text.secondary' }}>reservations must fit free memory before a step starts</Typography>}
        sx={{ pb: '6px' }}
      >
        <QueueTable queue={queue} />
      </Panel>

      <Dialog open={Boolean(registration)} onClose={() => setRegistration(null)} maxWidth="md" fullWidth>
        <DialogTitle>Register a machine</DialogTitle>
        <DialogContent>
          <Typography variant="body2" sx={{ mb: 1.5 }}>{registration?.instructions}</Typography>
          {registration?.install_command && <CodeBlock title="1. Install the worker (once per machine)" code={registration.install_command} />}
          <CodeBlock title={registration?.install_command ? '2. Join' : 'Command'} code={registration?.command || ''} />
          <Typography variant="caption" sx={{
            color: "text.secondary"
          }}>
            The join token expires {formatTime(registration?.token_expires_at)}.
          </Typography>
        </DialogContent>
        <DialogActions><Button onClick={() => setRegistration(null)}>Done</Button></DialogActions>
      </Dialog>
      {confirmDialog}
    </Box>
  );
}
