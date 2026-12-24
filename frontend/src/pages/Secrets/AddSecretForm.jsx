// "Add secret": name, write-only value, scope and stages.
import { useState } from 'react';
import { Box, Button, MenuItem, TextField, Typography } from '@mui/material';
import { Panel } from '../../components/ui';
import { compactInputSx, fieldLabelSx } from '../../components/ui/compactStyles';
import { MONO_STACK } from '../../components/Theme';
import RotationField from './RotationField';
import { rotationDays, rotationValid } from './rotation';
import SecretAccessFields from './SecretAccessFields';
import Can from '../../components/ui/Can.jsx';

const NAME = /^[A-Z][A-Z0-9_]*$/;

const Field = ({ label, id, children }) => (
  <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
    <Typography component="label" htmlFor={id} sx={fieldLabelSx}>{label}</Typography>
    {children}
  </Box>
);

export default function AddSecretForm({ stages, runs, kinds = [], onAdd, nameRef }) {
  // New secrets may be read by the first stage until the user picks others.
  const empty = { name: '', value: '', kind: '', scope: 'project', execution_id: null, stages: stages.length ? [stages[0].id] : [], rotation: '' };
  const [form, setForm] = useState(empty);
  const kind = kinds.find((k) => k.id === form.kind);
  const pickKind = (id) => {
    const next = kinds.find((k) => k.id === id);
    // The name follows the chosen type until the user types their own: it is replaced while it is empty or still the
    // previous type's suggestion.
    const untouched = !form.name || form.name === kind?.suggested_name;
    setForm({ ...form, kind: id, name: untouched ? (next?.suggested_name || '') : form.name });
  };
  const nameOk = NAME.test(form.name);
  const ready = nameOk && form.value && form.stages.length && (form.scope === 'project' || form.execution_id) && rotationValid(form.rotation);
  const submit = async () => {
    // The button stays enabled, as the design draws it; an incomplete form sends the user back to the name.
    if (!ready) { nameRef?.current?.focus(); return; }
    const { rotation, kind: kindId, ...body } = form;
    if (await onAdd({ ...body, kind: kindId || null, rotation_policy_days: rotationDays(rotation) })) setForm(empty);
  };
  return (
    <Panel variant="card" title="Add secret">
      {kinds.length > 0 && (
        <Field label="Type" id="secret-kind">
          <TextField
            id="secret-kind" select size="small" value={form.kind} sx={compactInputSx} onChange={(e) => pickKind(e.target.value)}
            slotProps={{ select: { displayEmpty: true, renderValue: (v) => (kinds.find((k) => k.id === v)?.label || 'Other (not checked)') } }}
            helperText={kind ? `${kind.used_for}. Paste: ${kind.format_hint}` : null}
          >
            <MenuItem value="">Other (not checked)</MenuItem>
            {kinds.map((k) => <MenuItem key={k.id} value={k.id}>{k.label}</MenuItem>)}
          </TextField>
        </Field>
      )}
      <Field label="Name" id="secret-name">
        <TextField
          id="secret-name" size="small" inputRef={nameRef} value={form.name} placeholder={kind?.suggested_name || 'KAGGLE_KEY'} sx={compactInputSx}
          error={Boolean(form.name) && !nameOk}
          helperText={form.name && !nameOk ? 'Upper case letters, digits and _ , starting with a letter' : null}
          slotProps={{ htmlInput: { style: { fontFamily: MONO_STACK } } }}
          onChange={(e) => setForm({ ...form, name: e.target.value.toUpperCase() })}
        />
      </Field>
      <Field label="Value" id="secret-value">
        <TextField
          id="secret-value" size="small" type="password" placeholder={kind?.placeholder || 'Paste value'} autoComplete="off" value={form.value}
          sx={compactInputSx} onChange={(e) => setForm({ ...form, value: e.target.value })}
        />
      </Field>
      <SecretAccessFields value={form} onChange={setForm} stages={stages} runs={runs} compact />
      <RotationField compact value={form.rotation} onChange={(rotation) => setForm({ ...form, rotation })} />
      <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>Values are injected into runs at start and never shown again.</Typography>
      <Box sx={{ display: 'flex', gap: 1, justifyContent: 'flex-end' }}>
        <Button variant="outlined" onClick={() => setForm(empty)}>Cancel</Button>
        <Can action="deploy" what="add a secret"><Button variant="contained" onClick={submit}>Add</Button></Can>
      </Box>
    </Panel>
  );
}
