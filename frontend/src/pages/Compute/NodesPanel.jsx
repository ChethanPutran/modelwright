// Compute nodes (D23 §12.3): each machine added as a node, its workers (compute units) with what its agent reports,
// and the unit actions; machines whose agent reports but that are not added yet; and the Add compute dialog.
import { useState } from 'react';
import {
  Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, Link, Table, TableBody, TableCell, TableHead,
  TableRow, Typography,
} from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import { DeleteOutlineOutlined, Edit, RestartAlt, StopCircleOutlined, PlayArrow, PauseCircleOutlineOutlined } from '@mui/icons-material';
import { ChoiceCard, Panel, StatusDot, compactTableSx, useConfirm } from '../../components/ui';
import ActionButton from '../../components/ui/ActionButton.jsx';
import Can from '../../components/ui/Can.jsx';
import { useApiData } from '../../hooks/useApiData';
import { runAction } from '../../utils/plannedAction';
import { formatAgo } from '../../utils/format';
import { addNode, checkReachability, getDiscoveredNodes, getNodes, removeNode } from './api';
import { askUnitAction } from './machineActions';
import WorkersEditor from './WorkersEditor';
import ReachabilityChecks from './ReachabilityChecks';
import { UNIT_LABEL, UNIT_TONE, machinePath } from './machineModel';

// Presentation only: the tone of node and unit states.
const NODE_TONE = { online: 'healthy', agent_lost: 'failed', waiting_for_agent: 'queued', draining: 'paused' };
const NODE_LABEL = { online: 'Online', agent_lost: 'Agent lost', waiting_for_agent: 'Waiting for its agent', draining: 'Draining' };

const loadNodes = async () => {
  const [nodes, discovered] = await Promise.all([getNodes(), getDiscoveredNodes()]);
  return { nodes, discovered };
};

const gpuText = (unit) => (unit.gpus.length ? `GPU ${unit.gpus.join(', ')}${unit.gpu_memory_fraction ? ` · ${Math.round(unit.gpu_memory_fraction * 100)}%` : ''}` : 'CPU');

function UnitsTable({ node, onAction }) {
  return (
    <Table size="small" aria-label={`Workers of ${node.name}`} sx={compactTableSx}>
      <TableHead>
        <TableRow>
          <TableCell>Worker</TableCell>
          <TableCell>Uses</TableCell>
          <TableCell>Pools</TableCell>
          <TableCell>State</TableCell>
          <TableCell align="right">Steps</TableCell>
          <TableCell sx={{ width: 120 }} />
        </TableRow>
      </TableHead>
      <TableBody>
        {node.units.map((u) => (
          <TableRow key={u.id}>
            <TableCell sx={{ fontWeight: 600 }}>{u.name}</TableCell>
            <TableCell>{gpuText(u)}</TableCell>
            <TableCell>{(u.pools.length ? u.pools : [u.gpus.length ? 'gpu' : 'cpu']).join(', ')}</TableCell>
            <TableCell>
              <StatusDot status={UNIT_TONE[u.state] || u.state} label={UNIT_LABEL[u.state] || u.state} variant="inline" />
              {(u.message || u.restarts > 0) && (
                <Typography component="span" sx={{ display: 'block', fontSize: 11, color: 'text.secondary' }}>
                  {[u.message, u.restarts ? `${u.restarts} restart${u.restarts > 1 ? 's' : ''}` : ''].filter(Boolean).join(' · ')}
                </Typography>
              )}
            </TableCell>
            <TableCell align="right">{u.active_steps}</TableCell>
            <TableCell sx={{ whiteSpace: 'nowrap' }}>
              <Can action="write" platform what="control a worker">
                <ActionButton icon={RestartAlt} label="Restart" aria-label={`Restart ${u.name}`} sx={{ mr: 0.5 }} onClick={() => onAction(node, u, 'restart')} />
                {u.desired === 'running'
                  ? <ActionButton icon={PauseCircleOutlineOutlined} label="Drain: finish the step, then stop" aria-label={`Drain ${u.name}`} sx={{ mr: 0.5 }} onClick={() => onAction(node, u, 'drain')} />
                  : <ActionButton icon={PlayArrow} label="Start" aria-label={`Start ${u.name}`} sx={{ mr: 0.5 }} onClick={() => onAction(node, u, 'start')} />}
                <ActionButton icon={StopCircleOutlined} label="Stop now: its step is queued again" color="error" aria-label={`Stop ${u.name} now`} onClick={() => onAction(node, u, 'stop_now')} />
              </Can>
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

function AddComputeDialog({ onClose, onAddThisMachine, onRegister }) {
  const [choice, setChoice] = useState('local');
  const go = () => (choice === 'local' ? onAddThisMachine() : choice === 'server' ? onRegister() : onClose());
  return (
    <Dialog open onClose={onClose} maxWidth="sm" fullWidth>
      <DialogTitle>Add compute</DialogTitle>
      <DialogContent sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
        <ChoiceCard title="This machine" selected={choice === 'local'} onSelect={() => setChoice('local')}
          description="The server the platform runs on. Its agent starts now with one worker per GPU plus a CPU worker; edit them after." />
        <ChoiceCard title="Another server" selected={choice === 'server'} onSelect={() => setChoice('server')}
          description="Get a one-time command to run on it. Its agent then reports here under Discovered; add it to choose its workers." />
        <ChoiceCard title="A GPU machine over SSH" selected={choice === 'ssh'} onSelect={() => setChoice('ssh')}
          description="Use Provision… below: the platform starts the agent over SSH or at a cloud provider." />
        <ChoiceCard title="A cloud provider" tag="coming soon" disabled selected={false} onSelect={() => {}}
          description="Create machines at a GPU cloud and attach them (D23 phase 7)." />
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Cancel</Button>
        <Button variant="contained" onClick={go}>{choice === 'ssh' ? 'Close' : 'Continue'}</Button>
      </DialogActions>
    </Dialog>
  );
}

export default function NodesPanel({ onMessage, onRegister }) {
  const { data, error, reload } = useApiData(loadNodes);
  const [editing, setEditing] = useState(null);
  const [adding, setAdding] = useState(false);
  const [confirm, confirmDialog] = useConfirm();
  const [checks, setChecks] = useState(null);
  const [checking, setChecking] = useState(false);

  const act = async (node, unit, action) => {
    const result = await askUnitAction(confirm, node.id, unit.name, action);
    if (!result) return;
    onMessage(result);
    reload();
  };
  const add = async (body, text) => {
    onMessage(await runAction(() => addNode(body), text));
    setAdding(false);
    reload();
  };
  const remove = async (node) => {
    const ok = await confirm({
      title: `Remove ${node.name}?`,
      message: 'Its plan is withdrawn: every worker finishes its step and stops. The machine stays registered; add it again to run workers.',
      confirmLabel: 'Remove', destructive: true,
    });
    if (!ok) return;
    onMessage(await runAction(() => removeNode(node.id), `Removed ${node.name}; its workers are finishing their steps.`));
    reload();
  };

  const check = async () => {
    setChecking(true);
    try {
      setChecks(await checkReachability());
    } catch (err) {
      onMessage({ severity: 'error', text: `The reachability check failed: ${err.message || err}` });
    } finally {
      setChecking(false);
    }
  };

  const nodes = data?.nodes || [];
  const discovered = data?.discovered || [];
  return (
    <Panel
      variant="card"
      title="Nodes and workers"
      actions={(
        <>
          <Button size="small" onClick={check} disabled={checking} sx={{ mr: 1 }}>{checking ? 'Checking…' : 'Check reachability'}</Button>
          <Can action="write" platform what="add compute"><Button size="small" variant="outlined" onClick={() => setAdding(true)}>Add compute…</Button></Can>
        </>
      )}
      sx={{ pb: '6px' }}
    >
      {error && <Alert severity="error" sx={{ mx: 2, mb: 1.5 }}>Could not list the nodes: {error}</Alert>}
      {checks && (
        <Box sx={{ mx: 2, mb: 1.5 }}>
          <Typography sx={{ fontSize: 12, color: 'text.secondary', mb: 0.5 }}>From the platform:</Typography>
          <ReachabilityChecks checks={checks} />
        </Box>
      )}
      {!error && !nodes.length && (
        <Typography
          variant="body2"
          sx={{
            color: "text.secondary",
            px: 2,
            pb: 1.5
          }}>
          No nodes yet. Add this machine or another server to run one isolated worker per GPU; until then, any shared worker takes any step.
        </Typography>
      )}
      {nodes.map((node) => (
        <Box key={node.id} sx={{ px: 2, pb: 1.5 }}>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap' }}>
            <Link component={RouterLink} to={machinePath(node.id)} underline="hover" color="inherit" sx={{ fontWeight: 600 }}>{node.name}</Link>
            <StatusDot status={NODE_TONE[node.status] || node.status} label={NODE_LABEL[node.status] || node.status} variant="inline" />
            <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>
              {[
                node.kind, `runtime ${node.runtime_resolved || node.runtime}`,
                node.applied_version !== null && node.applied_version < node.plan_version ? 'applying the latest plan' : null,
                node.agent_seen_at ? `agent seen ${formatAgo(node.agent_seen_at)}` : null,
              ].filter(Boolean).join(' · ')}
            </Typography>
            <Box sx={{ flex: 1 }} />
            <Can action="write" platform what="edit workers">
              <ActionButton icon={Edit} label="Edit workers…" aria-label={`Edit the workers of ${node.name}`} sx={{ mr: 0.5 }} onClick={() => setEditing(node)} />
              <ActionButton icon={DeleteOutlineOutlined} label="Remove…" color="error" aria-label={`Remove ${node.name}`} onClick={() => remove(node)} />
            </Can>
          </Box>
          {node.checks?.some((c) => !c.ok) && <ReachabilityChecks checks={node.checks.filter((c) => !c.ok)} />}
          <UnitsTable node={node} onAction={act} />
        </Box>
      ))}
      {discovered.length > 0 && (
        <Box sx={{ px: 2, pb: 1.5 }}>
          <Typography sx={{ fontWeight: 600, fontSize: 13, mb: 0.5 }}>Discovered</Typography>
          {discovered.map((d) => (
            <Box key={d.id} sx={{ py: 0.5 }}>
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
              <Link component={RouterLink} to={machinePath(d.id)} underline="hover" color="inherit" sx={{ fontSize: 13 }}>{d.id}</Link>
              <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>
                {`${d.gpus.length} GPU${d.gpus.length === 1 ? '' : 's'} · ${d.workers} worker${d.workers === 1 ? '' : 's'} · seen ${formatAgo(d.last_seen)}`}
              </Typography>
              <Can action="write" platform what="add a node">
                <Button size="small" onClick={() => add({ id: d.id, kind: 'registered', gpus: d.gpus }, `Added ${d.id}: one worker per GPU plus a CPU worker.`)}>Add</Button>
              </Can>
            </Box>
            {d.checks?.some((c) => !c.ok) && <ReachabilityChecks checks={d.checks.filter((c) => !c.ok)} />}
            </Box>
          ))}
        </Box>
      )}
      {adding && (
        <AddComputeDialog
          onClose={() => setAdding(false)}
          onRegister={() => { setAdding(false); onRegister(); }}
          onAddThisMachine={() => add({ kind: 'local', name: 'This machine' }, 'Added this machine; its agent is starting its workers.')}
        />
      )}
      {editing && (
        <WorkersEditor
          node={editing}
          onClose={() => setEditing(null)}
          onSaved={(text) => { setEditing(null); onMessage({ severity: 'success', text }); reload(); }}
        />
      )}
      {confirmDialog}
    </Panel>
  );
}
