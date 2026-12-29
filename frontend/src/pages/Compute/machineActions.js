// The machine and worker actions of the Compute screen and the machine page: each asks first when it must, then calls
// the API. Each returns the message to show ({ severity, text }), or null when the person cancelled.
import { runAction } from '../../utils/plannedAction';
import { removeMachine, renameMachine, unitAction } from './api';

export async function askRename(confirm, machine) {
  const name = await confirm({ title: `Rename ${machine.id}`, input: { label: 'Name', value: machine.name }, confirmLabel: 'Rename' });
  if (!name || name === machine.name) return null;
  return runAction(() => renameMachine(machine.id, name), `Renamed to ${name}.`);
}

export async function askRemove(confirm, machine) {
  const ok = await confirm({
    title: `Remove ${machine.name}?`,
    message: 'The machine stopped reporting and is forgotten, and its registration is revoked. Its past runs are kept. '
      + 'To bring it back, register it again.',
    confirmLabel: 'Remove', destructive: true,
  });
  return ok ? runAction(() => removeMachine(machine.id), `Removed ${machine.name}.`) : null;
}

/** A unit action (restart, drain, start, stop_now) on unit `name` of node `nodeId`; stopping now asks first. */
export async function askUnitAction(confirm, nodeId, name, action) {
  const id = `${nodeId}/${name}`;
  if (action === 'stop_now') {
    const ok = await confirm({
      title: `Stop ${id} now?`,
      message: 'Its worker is killed; the step it runs is queued again and resumes from its latest checkpoint when it has one. The plan keeps the worker, so its agent starts it again.',
      confirmLabel: 'Stop now', destructive: true,
    });
    if (!ok) return null;
  }
  return runAction(() => unitAction(nodeId, name, action), `${id}: ${action.replace('_', ' ')} requested.`);
}

/** Drain every unit in `names` of node `nodeId` (finish their steps, then stop), after asking. */
export async function askDrainAll(confirm, nodeId, names) {
  const ok = await confirm({
    title: `Drain every worker of ${nodeId}?`,
    message: `${names.join(', ')} finish the step they run, then stop; the plan keeps them stopped until you start them.`,
    confirmLabel: 'Drain all',
  });
  if (!ok) return null;
  const results = await Promise.all(names.map((name) => runAction(() => unitAction(nodeId, name, 'drain'), name)));
  const failed = results.map((r, i) => (r.severity === 'error' ? `${names[i]}: ${r.text}` : null)).filter(Boolean);
  return failed.length
    ? { severity: 'error', text: failed.join(' ') }
    : { severity: 'success', text: `Draining ${names.join(', ')}.` };
}
