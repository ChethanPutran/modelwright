// Secrets (d21 "Secrets"): write-only secrets of the current project, which stages may read them, rotation, and
// recent reads and denials.
import { useRef, useState } from 'react';
import {
  Alert, Box, Button, Link, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow, Typography,
} from '@mui/material';
import { Callout, PageHeading, Panel, compactTableSx, designPageSx, smallButtonSx, useConfirm } from '../../components/ui';
import Tag from '../../components/ui/Tag';
import WorkspaceSettingsPane from '../../components/WorkspaceSettingsPane';
import { MONO_STACK } from '../../components/Theme';
import { keyLabel } from '../../utils/metricFormat';
import { useApiData } from '../../hooks/useApiData';
import { runAction } from '../../utils/plannedAction';
import { formatLastSeen, formatShortDate } from '../../utils/format';
import { createSecret, deleteSecret, loadSecrets, rotateSecret, updateSecret } from './api';
import AddSecretForm from './AddSecretForm';
import { policyText } from './rotation';
import { EditSecretDialog, RotateSecretDialog } from './SecretDialogs';
import Can from '../../components/ui/Can.jsx';

const DUE = { due_soon: 'warning.main', overdue: 'error.main' };
const daysSince = (iso) => Math.round((Date.now() - new Date(iso).getTime()) / 86400000);

export default function Secrets() {
  const { data, error, loading, reload } = useApiData(loadSecrets);
  const [message, setMessage] = useState(null);
  const [editing, setEditing] = useState(null);
  const [rotating, setRotating] = useState(null);
  const nameRef = useRef(null);
  const [confirm, confirmDialog] = useConfirm();

  const act = async (action, doneText) => {
    const result = await runAction(action, doneText);
    setMessage(result);
    if (result.severity === 'success') reload();
    return result.severity === 'success';
  };

  if (loading) return <><WorkspaceSettingsPane active="secrets" /><LinearProgress /></>;
  if (error) return <><WorkspaceSettingsPane active="secrets" /><Alert severity="error">Could not load secrets: {error}</Alert></>;

  const { secrets, usage, stages, projectName, runs, kinds } = data;
  const stageLabel = (id) => stages.find((s) => s.id === id)?.label || keyLabel(id);
  const due = secrets.filter((s) => DUE[s.rotation_state]);

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '12px', minWidth: 0, ...designPageSx(14, 18) }}>
      <WorkspaceSettingsPane active="secrets" />
      <PageHeading
        title="Secrets"
        subtitle={`Encrypted at rest · ${secrets.length} ${secrets.length === 1 ? 'secret' : 'secrets'} in ${projectName}`}
      >
        <Can action="deploy" what="add a secret"><Button variant="contained" onClick={() => nameRef.current?.focus()}>Add Secret…</Button></Can>
      </PageHeading>

      {message && <Alert severity={message.severity} onClose={() => setMessage(null)}>{message.text}</Alert>}

      {due.map((s) => (
        <Callout
          key={s.name}
          tone="warning"
          mark="▲"
          action={<Can action="deploy" what="rotate a secret"><Button size="small" variant="outlined" sx={smallButtonSx} onClick={() => setRotating(s)}>Rotate…</Button></Can>}
        >
          <b>{s.rotation_state === 'overdue' ? 'Rotation overdue:' : 'Rotate soon:'}</b>
          {` ${s.name} was last rotated ${daysSince(s.rotated_at)} days ago (policy: every ${s.rotation_policy_days} days).`}
        </Callout>
      ))}

      <Panel variant="card" sx={{ pb: '6px' }}>
        {secrets.length === 0 ? (
          <Typography variant="body2" sx={{
            color: "text.secondary"
          }}>No secrets in this project yet.</Typography>
        ) : (
          <Table size="small" aria-label="Secrets" sx={compactTableSx}>
            <TableHead>
              <TableRow>
                <TableCell>Name</TableCell>
                <TableCell>Value</TableCell>
                <TableCell>Scope</TableCell>
                <TableCell>Stages that may use it</TableCell>
                <TableCell>Created by</TableCell>
                <TableCell>Rotated</TableCell>
                <TableCell />
              </TableRow>
            </TableHead>
            <TableBody>
              {secrets.map((s) => (
                <TableRow key={s.name}>
                  <TableCell sx={{ fontFamily: MONO_STACK, fontWeight: 600, lineHeight: '1.55 !important' }}>{s.name}</TableCell>
                  <TableCell sx={{ fontFamily: MONO_STACK, fontSize: '11px !important', lineHeight: '1.55 !important', color: 'text.secondary' }} aria-label="hidden value">••••••••</TableCell>
                  <TableCell>{s.scope_label}</TableCell>
                  <TableCell>
                    <Box sx={{ display: 'flex', gap: 0.5, flexWrap: 'wrap' }}>
                      {s.stages.map((id) => <Tag key={id} label={stageLabel(id)} />)}
                    </Box>
                  </TableCell>
                  <TableCell>{s.created_by?.name}</TableCell>
                  <TableCell sx={{ color: DUE[s.rotation_state] || 'text.secondary' }}>
                    {`${formatShortDate(s.rotated_at)}${DUE[s.rotation_state] ? ` · ${s.rotation_state === 'overdue' ? 'overdue' : 'rotate soon'}` : ''}`}
                    {s.rotation_policy_days ? <Box component="span" sx={{ display: 'block', fontSize: 11, color: 'text.secondary' }}>{policyText(s.rotation_policy_days)}</Box> : null}
                  </TableCell>
                  <TableCell>
                    <Link
                      component="button"
                      underline="none"
                      onClick={() => setEditing(s)}
                      sx={{
                        color: "primary.dark",
                        fontSize: 12,
                        verticalAlign: 'baseline'
                      }}>Edit</Link>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Panel>

      <Box sx={{ display: 'grid', gap: '12px', gridTemplateColumns: { xs: '1fr', md: 'minmax(0, 1fr) minmax(0, 1fr)' } }}>
        <AddSecretForm
          nameRef={nameRef} stages={stages} runs={runs} kinds={kinds}
          onAdd={(form) => act(() => createSecret(form), `${form.name} added.`)}
        />
        <Panel variant="card" title="Recent use">
          {usage.items.length === 0 && <Typography variant="body2" sx={{
            color: "text.secondary"
          }}>No secret has been read yet.</Typography>}
          {usage.items.map((u) => (
            <Box key={u.id} sx={{ display: 'flex', gap: 1, fontSize: 12, lineHeight: 1.4 }}>
              <Typography component="span" sx={{ width: 150, flexShrink: 0, fontFamily: MONO_STACK, fontSize: 11, lineHeight: '1.55 !important' }} noWrap>{u.name}</Typography>
              <Box sx={{ display: 'flex', flexDirection: 'column' }}>
                <Typography component="span" sx={{ fontSize: 12, lineHeight: '1.4 !important' }}>{u.description}</Typography>
                <Typography
                  variant="caption"
                  sx={{
                    color: "text.secondary",
                    lineHeight: '1.4 !important'
                  }}>{formatLastSeen(u.at)}</Typography>
              </Box>
            </Box>
          ))}
          <Typography variant="caption" component="div" sx={{
            color: "text.secondary"
          }}>
            Logs never contain secret values; known patterns are masked.
          </Typography>
        </Panel>
      </Box>

      {editing && (
        <EditSecretDialog
          secret={editing} stages={stages} runs={runs} onClose={() => setEditing(null)}
          onRotate={(s) => { setEditing(null); setRotating(s); }}
          onSave={(s, form) => { setEditing(null); act(() => updateSecret(s.name, form), `${s.name} updated.`); }}
          onDelete={async (s) => {
            const ok = await confirm({ title: `Delete ${s.name}?`, message: 'Runs that need it will fail.', confirmLabel: 'Delete', destructive: true });
            if (!ok) return;
            setEditing(null);
            act(() => deleteSecret(s.name), `${s.name} deleted.`);
          }}
        />
      )}
      {confirmDialog}
      {rotating && (
        <RotateSecretDialog
          secret={rotating} onClose={() => setRotating(null)}
          onRotate={(s, value) => { setRotating(null); act(() => rotateSecret(s.name, value), `${s.name} rotated.`); }}
        />
      )}
    </Box>
  );
}
