// One machine (D28): its state and hardware, the steps on it now, its workers, what its agent reaches, its usage and
// the steps that ran on it. Live parts refresh every 5 s. A project member (not a platform admin) gets a read-only view
// from the server (`read_only`): only their projects' steps, without the node, checks, usage or actions (D28 §7).
import { useState } from 'react';
import { Alert, Box, Button, LinearProgress, Typography } from '@mui/material';
import { useParams } from 'react-router-dom';
import { PageHeading, Panel, StatusDot, UsageMeter, designPageSx, useConfirm } from '../../../components/ui';
import Can from '../../../components/ui/Can.jsx';
import WorkspaceSettingsPane from '../../../components/WorkspaceSettingsPane';
import { useApiData } from '../../../hooks/useApiData';
import usePermissions from '../../../hooks/usePermissions.js';
import usePolling from '../../../hooks/usePolling';
import { formatAgo, formatTime } from '../../../utils/format';
import { getMachine } from '../api';
import { askDrainAll, askRemove, askRename, askUnitAction } from '../machineActions';
import { MACHINE_LABEL, MACHINE_TONE, drainable, hardwareText } from '../machineModel';
import ReachabilityChecks from '../ReachabilityChecks';
import CurrentJobsTable from './CurrentJobsTable';
import HistoryPanel from './HistoryPanel';
import UsagePanel from './UsagePanel';
import WorkerLogDialog from './WorkerLogDialog';
import WorkersTable from './WorkersTable';

const LIVE_MS = 5000;
const COMPUTE_BACK = { to: '/compute', label: 'Compute' };
const RUNS_BACK = { to: '/dashboard?tab=runs', label: 'Runs' };
const METERS = [['cpu_percent', 'CPU'], ['memory_percent', 'Memory'], ['gpu_percent', 'GPU'], ['vram_percent', 'VRAM']];

function headline(d) {
  const m = d.machine;
  const node = d.node;
  return [
    MACHINE_LABEL[d.status] || d.status,
    m?.last_heartbeat_at ? `last heartbeat ${formatAgo(m.last_heartbeat_at)}` : null,
    node ? `runtime ${node.runtime_resolved || node.runtime}` : null,
    node?.applied_version ? `plan v${node.applied_version} applied${node.applied_version < node.plan_version ? ` (v${node.plan_version} on its way)` : ''}` : null,
    d.id !== d.name ? d.id : null,
  ].filter(Boolean).join(' · ');
}

export default function MachineDetail() {
  const { machineId } = useParams();
  const { can } = usePermissions();
  const { data, error, reload } = useApiData(() => getMachine(machineId), `machine:${machineId}`);
  const [message, setMessage] = useState(null);
  const [logOf, setLogOf] = useState(null); // the unit whose log is open
  const [confirm, confirmDialog] = useConfirm();
  const [now, setNow] = useState(() => Date.now());
  usePolling(() => { setNow(Date.now()); reload(); }, { busy: true, fastMs: LIVE_MS, idleMs: LIVE_MS });

  const after = (result) => {
    if (!result) return;
    setMessage(result);
    reload();
  };

  if (!data && !error) return <><WorkspaceSettingsPane active="compute" /><LinearProgress /></>;
  if (!data) {
    return (
      <>
        <WorkspaceSettingsPane active="compute" />
        <PageHeading title={machineId} back={can('admin', true) ? COMPUTE_BACK : RUNS_BACK} />
        <Alert severity="error" sx={{ m: 2 }}>Could not load the machine: {error}</Alert>
      </>
    );
  }

  const d = data;
  const m = d.machine;
  const toDrain = drainable(d.workers);
  const back = d.read_only ? RUNS_BACK : COMPUTE_BACK;
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '12px', minWidth: 0, ...designPageSx(14, 18) }}>
      <WorkspaceSettingsPane active="compute" />
      <PageHeading title={d.name} subtitle={headline(d)} back={back}>
        {m?.editable && <Can action="write" platform what="rename a machine"><Button onClick={async () => after(await askRename(confirm, m))}>Rename…</Button></Can>}
        {d.node && toDrain.length > 0 && (
          <Can action="write" platform what="drain workers">
            <Button onClick={async () => after(await askDrainAll(confirm, d.node.id, toDrain.map((w) => w.unit)))}>Drain all…</Button>
          </Can>
        )}
        {m?.removable && <Can action="write" platform what="remove a machine"><Button color="error" onClick={async () => after(await askRemove(confirm, m))}>Remove…</Button></Can>}
      </PageHeading>

      {message && <Alert severity={message.severity} onClose={() => setMessage(null)}>{message.text}</Alert>}
      {d.warning && <Alert severity="warning">{d.warning}</Alert>}
      {d.read_only && <Alert severity="info">You see the steps of your projects on this machine; platform admins manage it.</Alert>}
      {error && <Alert severity="warning">Could not refresh: {error}</Alert>}

      <Panel variant="card" title="Machine">
        <Box sx={{ display: 'flex', alignItems: 'center', gap: '18px', flexWrap: 'wrap', opacity: d.status === 'lost' ? 0.6 : 1 }}>
          <StatusDot status={MACHINE_TONE[d.status] || d.status} label={MACHINE_LABEL[d.status] || d.status} variant="inline" />
          <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{m ? hardwareText(m.hardware) : 'No worker has reported its hardware.'}</Typography>
          <Box sx={{ flex: 1 }} />
          {m?.usage && METERS.map(([key, label]) => (
            <Box key={key} sx={{ width: 120 }}>
              <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{label}</Typography>
              <UsageMeter percent={m.usage[key]} labelWidth={30} trackColor="background.track" tip={`${label} ${m.usage[key] === null || m.usage[key] === undefined ? 'not available' : `${Math.round(m.usage[key])}%`}`} />
            </Box>
          ))}
        </Box>
      </Panel>

      <Panel variant="card" title={`Current jobs (${d.current.length})`} sx={{ pb: '6px' }}>
        <CurrentJobsTable jobs={d.current} machineId={d.id} now={now} />
      </Panel>

      <Panel
        variant="card"
        title="Workers"
        actions={!d.node && m?.editable && d.workers.length > 0 ? ( // editable: shared workers, where nodes exist
          <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>Add it as a node under Compute › Nodes and workers to manage its workers</Typography>
        ) : null}
        sx={{ pb: '6px' }}
      >
        <WorkersTable
          workers={d.workers}
          onAction={async (w, action) => after(await askUnitAction(confirm, d.node.id, w.unit, action))}
          onLog={(w) => setLogOf(w.unit)}
        />
      </Panel>

      {!d.read_only && <Panel
        variant="card"
        title="Reachability"
        actions={d.checks_at ? <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{`checked ${formatTime(d.checks_at)}, when its agent started`}</Typography> : null}
      >
        {d.checks.length
          ? <Box><ReachabilityChecks checks={d.checks} /></Box>
          : <Typography variant="body2" sx={{ color: 'text.secondary' }}>No node agent on this machine has reported its checks.</Typography>}
      </Panel>}

      {!d.read_only && <UsagePanel machineId={d.id} name={d.name} />}
      <HistoryPanel machineId={d.id} counts={d.counts_24h} />
      <WorkerLogDialog machineId={d.id} unit={logOf} onClose={() => setLogOf(null)} />
      {confirmDialog}
    </Box>
  );
}
