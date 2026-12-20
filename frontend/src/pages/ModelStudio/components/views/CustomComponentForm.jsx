// The editor of a custom component (d21 "ComponentLibrary"): name, category, ports, parameters, forward source and
// shape rule (plus __init__ for the layers it owns). Run Test saves the draft and runs the sandboxed test; Register
// makes a tested draft available in the palette.
import { useState } from 'react';
import { Alert, Box, Button, InputBase, Link } from '@mui/material';
import { MONO_STACK } from '../../../../components/Theme';
import { errorText, shapeText } from './viewUtils.js';
import {
  createCustomComponent, deleteCustomComponent, registerCustomComponent, testCustomComponent, updateCustomComponent,
} from '../../api.js';
import Can from '../../../../components/ui/Can.jsx';

const SEC = { fontSize: 11, fontWeight: 600, color: 'text.secondary' };
const INP = {
  minHeight: 26, border: 1, borderColor: 'graph.field', borderRadius: '5px', px: 1, fontSize: 12, bgcolor: 'background.paper',
  '& input, & textarea': { p: 0 },
};
const MONO = { fontFamily: MONO_STACK, fontSize: 11 };
const ADD = { fontSize: 11, color: 'primary.dark' };

const Field = ({ label, action, children }) => (
  <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px', fontSize: 12 }}>
    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
      <Box component="span" sx={{ ...SEC, flex: 1 }}>{label}</Box>
      {action}
    </Box>
    {children}
  </Box>
);

const toForm = (c, category) => ({
  name: c?.name || '',
  category: c?.category || category || '',
  ports: (c?.ports || []).map((p) => ({ ...p })),
  params: (c?.params || []).map((p) => paramText(p)),
  init_source: c?.init_source || '',
  forward_source: c?.forward_source || '',
  shape_rule: c?.shape_rule || '',
});

/** "kernel_size: int = 7" */
const paramText = (p) => `${p.name}${p.type ? `: ${p.type}` : ''}${p.default == null || p.default === '' ? '' : ` = ${String(p.default)}`}`;

/** Parse "kernel_size: int = 7" back into {name, type, default}. */
const parseParam = (text) => {
  const m = String(text).match(/^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*(int|float|bool|str))?\s*(?:=\s*(.*?))?\s*$/);
  if (!m) return null;
  const [, name, type = 'int', raw] = m;
  let value = raw ?? null;
  if (value !== null && (type === 'int' || type === 'float')) value = Number.isNaN(Number(value)) ? value : Number(value);
  if (value !== null && type === 'bool') value = value === 'true' || value === 'True';
  return { name, type, default: value };
};

const testText = (t) =>
  t.ok
    ? `Test passed: ${Object.values(t.input_shapes || {}).map(shapeText).join(', ')} → ${Object.values(t.output_shapes || {}).map(shapeText).join(', ')} · ${t.parameters} params${t.matches_rule ? ', matches PyTorch' : ', does NOT match the shape rule'}`
    : `Test failed: ${t.error || 'shapes differ from the rule'}`;

export default function CustomComponentForm({ component, categories, defaultCategory, onSaved, onDeleted }) {
  const [form, setForm] = useState(() => toForm(component, defaultCategory));
  const [busy, setBusy] = useState(null);
  const [notice, setNotice] = useState(null);
  const [test, setTest] = useState(component?.last_test || null);
  const set = (patch) => setForm((f) => ({ ...f, ...patch }));
  const setRow = (list, i, value) => set({ [list]: form[list].map((r, j) => (j === i ? value : r)) });
  const body = () => ({ ...form, params: form.params.map(parseParam).filter(Boolean) });

  const run = (label, call, done) => {
    setBusy(label);
    setNotice(null);
    return call()
      .then((r) => {
        return done?.(r);
      })
      .catch((err) => setNotice({ severity: 'error', text: errorText(err) }))
      .finally(() => setBusy(null));
  };

  const id = component?.id;
  // Run Test saves the draft first, so the test runs on what is in the form.
  const runTest = () =>
    run('test', () => (id ? updateCustomComponent(id, body()) : createCustomComponent(body())), (saved) => {
      if (!id) onSaved(saved);
      const target = id || saved?.id;
      if (target) return run('test', () => testCustomComponent(target), (r) => setTest(r));
      return null;
    });

  return (
    <Box sx={{ p: '12px 16px', display: 'flex', flexDirection: 'column', gap: '10px' }}>
      <Field label="Name">
        <InputBase value={form.name} onChange={(e) => set({ name: e.target.value })} inputProps={{ 'aria-label': 'Name' }} sx={INP} />
      </Field>
      <Field label="Category">
        <Box
          component="select"
          aria-label="Category"
          value={categories.some((c) => c.id === form.category) ? form.category : ''}
          onChange={(e) => set({ category: e.target.value })}
          sx={{ ...INP, height: 26, font: 'inherit', fontSize: 12, color: 'text.primary' }}
        >
          {categories.map((c) => <option key={c.id} value={c.id}>{c.label}</option>)}
        </Box>
      </Field>

      <Field
        label="Ports"
        action={
          <>
            <Link component="button" underline="none" sx={ADD} onClick={() => set({ ports: [...form.ports, { direction: 'in', name: '', shape: '' }] })}>+ in</Link>
            <Link component="button" underline="none" sx={ADD} onClick={() => set({ ports: [...form.ports, { direction: 'out', name: '', shape: '' }] })}>+ out</Link>
          </>
        }
      >
        {form.ports.map((p, i) => (
          <Box key={i} sx={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
            <Box component="span" sx={{ fontSize: 10, width: 26, fontWeight: 600, color: p.direction === 'in' ? 'info.main' : 'success.main' }}>{p.direction}</Box>
            <InputBase
              value={p.name}
              placeholder="name"
              onChange={(e) => setRow('ports', i, { ...p, name: e.target.value })}
              onBlur={() => !p.name && !p.shape && set({ ports: form.ports.filter((_, j) => j !== i) })}
              inputProps={{ 'aria-label': `${p.direction} port name` }}
              sx={{ ...INP, width: 46 }}
            />
            <InputBase
              value={p.shape}
              placeholder="[B, C, H, W]"
              onChange={(e) => setRow('ports', i, { ...p, shape: e.target.value })}
              inputProps={{ 'aria-label': `${p.direction} port shape` }}
              sx={{ ...INP, ...MONO, flex: 1 }}
            />
          </Box>
        ))}
      </Field>

      <Field label="Parameters" action={<Link component="button" underline="none" sx={ADD} onClick={() => set({ params: [...form.params, ''] })}>+ add</Link>}>
        <Box sx={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
          {form.params.map((p, i) => (
            <InputBase
              key={i}
              value={p}
              placeholder="name: int = 1"
              title="name: type = default (empty to remove)"
              error={Boolean(p) && !parseParam(p)}
              onChange={(e) => setRow('params', i, e.target.value)}
              onBlur={() => !p.trim() && set({ params: form.params.filter((_, j) => j !== i) })}
              inputProps={{ 'aria-label': 'Parameter' }}
              sx={{ ...INP, flex: '1 1 110px', '&.Mui-error': { borderColor: 'error.main' } }}
            />
          ))}
        </Box>
      </Field>

      <Field label="__init__">
        <InputBase multiline value={form.init_source} onChange={(e) => set({ init_source: e.target.value })} inputProps={{ 'aria-label': '__init__ source', spellCheck: false }} sx={{ ...INP, ...MONO, p: '6px 10px', borderRadius: '6px' }} />
      </Field>
      <Field label="forward">
        <InputBase
          multiline
          minRows={4}
          value={form.forward_source}
          onChange={(e) => set({ forward_source: e.target.value })}
          inputProps={{ 'aria-label': 'forward source', spellCheck: false }}
          sx={{ ...INP, ...MONO, lineHeight: 1.55, p: '8px 10px', borderRadius: '6px', '& textarea': { p: 0, whiteSpace: 'pre', overflowX: 'auto' } }}
        />
      </Field>
      <Field label="Shape rule">
        <InputBase value={form.shape_rule} onChange={(e) => set({ shape_rule: e.target.value })} inputProps={{ 'aria-label': 'Shape rule' }} sx={{ ...INP, ...MONO }} />
      </Field>

      {test && (
        <Box sx={{ p: '8px 10px', borderRadius: '8px', fontSize: 12, lineHeight: 1.45, bgcolor: test.ok && test.matches_rule ? 'graph.successTint' : 'graph.noteBg', color: test.ok && test.matches_rule ? 'success.main' : 'error.main' }}>
          ● {testText(test)}
        </Box>
      )}
      {notice && <Alert severity={notice.severity} sx={{ fontSize: 12 }}>{notice.text}</Alert>}

      <Box sx={{ display: 'flex', gap: 1, alignItems: 'center' }}>
        <Can action="write" what="test a component"><Button variant="outlined" disabled={Boolean(busy) || !form.name} onClick={runTest}>Run Test</Button></Can>
        {id && (
          <Link component="button" underline="none" disabled={Boolean(busy)} sx={{ fontSize: 11, color: 'error.main' }} onClick={() => run('delete', () => deleteCustomComponent(id), () => onDeleted(id))}>
            Delete
          </Link>
        )}
        <Box sx={{ flex: 1 }} />
        <Can action="write" what="register a component"><Button
          variant="contained"
          disabled={Boolean(busy) || !id || !(test?.ok && test?.matches_rule) || component?.status === 'registered'}
          title={test?.ok ? '' : 'Run a passing test first'}
          onClick={() => run('register', () => registerCustomComponent(id), (r) => onSaved(r))}
          sx={{ px: '14px' }}
        >
          {component?.status === 'registered' ? 'Registered' : 'Register'}
        </Button></Can>
      </Box>
    </Box>
  );
}
