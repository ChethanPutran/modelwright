// Export a model version to a portable format (d21 "Export"): a dialog over the model's page with the formats and
// their status for this model, the chosen format's options (the backend's option schema), the support check, and the
// export saved as an artifact.
import { useCallback, useState } from 'react';
import { Alert, Box, Button, Dialog } from '@mui/material';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { SegmentedControl } from '../../components/ui';
import { catalogDefaults } from '../../components/ui/catalogFields';
import { useApiData } from '../../hooks/useApiData';
import { runAction } from '../../utils/plannedAction';
import { formatBytes } from '../../utils/format';
import { keyLabel } from '../../utils/metricFormat';
import { getExportFormats, startExport } from './api';
import Models from './index';
import Can from '../../components/ui/Can.jsx';

// The status mark and colour of a format row.
const MARK = {
  supported: { mark: '✓', color: 'success.main' },
  not_applicable: { mark: '–', color: 'text.secondary' },
  unsupported: { mark: '–', color: 'text.secondary' },
  coming_soon: { mark: '◷', color: 'text.secondary' },
};
const statusText = (f) => f.reason || keyLabel(f.status);
const SEC = { fontSize: 12, fontWeight: 600, color: 'text.secondary' };
const INPUT = {
  height: 26, border: 1, borderColor: 'line.frame', borderRadius: '5px', px: '8px', py: 0, fontSize: 12, bgcolor: 'background.paper',
  // content-box, as in the design's CSS: 26 px plus the border.
  boxSizing: 'content-box', font: 'inherit', color: 'text.primary', outline: 'none',
};

// The designs' checkbox: a 14 px square, filled with a tick when on.
const Check = ({ checked, onChange, label, disabled }) => (
  <Box component="label" sx={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: 12, cursor: 'pointer', opacity: disabled ? 0.55 : 1 }}>
    <Box component="input" type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)}
         sx={{ position: 'absolute', opacity: 0, width: 0, height: 0 }} />
    <Box component="span" aria-hidden sx={{
      width: 14, height: 14, borderRadius: '3px', boxSizing: 'border-box', display: 'flex', alignItems: 'center', justifyContent: 'center',
      fontSize: 12, ...(checked ? { bgcolor: 'primary.fill', color: 'primary.contrastText' } : { border: 1, borderColor: 'line.frame' }),
    }}>{checked ? '✓' : ''}</Box>
    {label}
  </Box>
);

const numberText = (v, display) => (display === 'scientific' && typeof v === 'number' ? v.toExponential() : String(v ?? ''));

// One option field, drawn as the design draws it; the schema (type, options, display) comes from the backend.
function Field({ field, values, set }) {
  const v = values[field.name];
  const off = field.depends_on ? !values[field.depends_on] : false;
  if (field.type === 'boolean' || field.type === 'checkbox') {
    return <Check checked={Boolean(v)} onChange={(x) => set(field.name, x)} label={field.label} />;
  }
  if (field.type === 'select' && field.display === 'segmented') {
    return (
      <SegmentedControl variant="pill" ariaLabel={field.label} value={v} onChange={(x) => set(field.name, x)} sx={{ alignSelf: 'flex-start' }}
                        options={(field.options || []).map((o) => ({ id: o.value, label: o.label }))} />
    );
  }
  if (field.type === 'select') {
    // The design's .inp with the value and a ▾; a transparent native select on top does the choosing.
    const current = (field.options || []).find((o) => o.value === v);
    return (
      <Box sx={{ ...INPUT, width: 120, position: 'relative', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        {current ? current.label : String(v ?? '')} <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>▾</Box>
        <Box component="select" aria-label={field.label} value={v ?? ''} onChange={(e) => {
          const o = (field.options || []).find((x) => String(x.value) === e.target.value);
          set(field.name, o ? o.value : e.target.value);
        }} sx={{ position: 'absolute', inset: 0, opacity: 0, cursor: 'pointer', width: '100%' }}>
          {(field.options || []).map((o) => <option key={String(o.value)} value={o.value} disabled={o.disabled}>{o.label}</option>)}
        </Box>
      </Box>
    );
  }
  const input = (
    <Box component="input" aria-label={field.label} disabled={off} defaultValue={numberText(v, field.display)}
         onChange={(e) => set(field.name, field.type === 'number' ? Number(e.target.value) : e.target.value)}
         sx={{ ...INPUT, width: field.type === 'number' ? 60 : 200 }} />
  );
  // A field that depends on a checkbox sits under it, indented past the box, with its label beside it.
  return field.depends_on ? (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: 12, pl: '22px' }}>
      <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>{field.label}</Box>
      {input}
    </Box>
  ) : input;
}

// Fields in their groups: a field without a group is its own section headed by its label.
const sections = (fields) => fields.reduce((out, f) => {
  const title = f.group || f.label;
  const last = out[out.length - 1];
  if (f.group && last?.title === f.group) last.fields.push(f);
  else out.push({ title, fields: [f] });
  return out;
}, []);

function FormatOptions({ format, values, setValues }) {
  const set = (key, value) => setValues({ ...values, [key]: value });
  const check = format.check;
  if (format.status !== 'supported') {
    return (
      <Box sx={{ fontSize: 12, color: 'text.secondary', display: 'flex', flexDirection: 'column', alignItems: 'flex-start', gap: '10px' }}>
        {statusText(format)}
        {format.plugin && <Button size="small" variant="outlined" component={Link} to="/plugins">Open Plugins</Button>}
      </Box>
    );
  }
  return (
    <>
      {sections(format.fields || []).map((sec) => (
        <Box key={sec.title} sx={{ display: 'flex', flexDirection: 'column', gap: '4px', fontSize: 12 }}>
          <Box component="span" sx={SEC}>{sec.title}</Box>
          {sec.fields.map((f) => <Field key={f.name} field={f} values={values} set={set} />)}
        </Box>
      ))}
      {check && (
        <Box sx={{
          p: '10px 12px', borderRadius: '8px', fontSize: 12, lineHeight: 1.45,
          ...(check.supported ? { bgcolor: 'graph.addedTint', color: 'success.main' } : { bgcolor: 'graph.noteBg', color: 'graph.noteText' }),
        }}>
          {`${check.supported ? '✓ Supported' : 'Not supported'}: ${check.message}`}
          {check.estimated_size_bytes ? ` Estimated file size ${formatBytes(check.estimated_size_bytes, 'B', 1)}.` : ''}
          {check.unsupported_components?.length ? ` Unsupported: ${check.unsupported_components.join(', ')}.` : ''}
        </Box>
      )}
    </>
  );
}

function ExportDialog({ name, version, data, onClose }) {
  const [chosen, setChosen] = useState(null);
  const [notice, setNotice] = useState(null);
  const formats = data.formats || [];
  const format = formats.find((f) => f.id === chosen) || formats.find((f) => f.id === data.default_format) || formats[0];
  const [values, setValues] = useState(() => catalogDefaults(format?.fields || []));
  const choose = (f) => {
    setChosen(f.id);
    setValues(catalogDefaults(f.fields || []));
  };
  const run = async () => {
    setNotice(await runAction(
      () => startExport(name, version, { format: format.id, options: values, artifact_name: format.default_artifact_name || null }),
      (r) => `Export started (job ${r.job_id}); the file is saved to Artifacts.`,
    ));
  };
  const canExport = format?.status === 'supported' && !(format.check && !format.check.supported);
  return (
    <Box role="dialog" aria-label="Export model" sx={{
      width: '100%', bgcolor: 'background.paper', border: 1, borderColor: 'line.frame', borderRadius: '14px',
      boxShadow: '0 30px 80px rgba(0,0,0,0.30)', overflow: 'hidden', display: 'flex', flexDirection: 'column', lineHeight: 'normal',
    }}>
      <Box sx={{ p: '16px 20px 12px', borderBottom: 1, borderColor: 'divider', display: 'flex', flexDirection: 'column', gap: '2px' }}>
        <Box component="h2" sx={{ m: 0, fontSize: 15, fontWeight: 700, lineHeight: 'normal' }}>{`Export ${name} v${version}`}</Box>
        <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>
          {[`${keyLabel(data.model_kind)} model`,
            data.parameters != null && `${(data.parameters / 1e6).toFixed(1)} M parameters`,
            data.input_spec && `input ${data.input_spec}`].filter(Boolean).join(' · ')}
        </Box>
      </Box>
      <Box sx={{ display: 'flex', flexDirection: { xs: 'column', md: 'row' }, minHeight: 420 }}>
        <Box role="radiogroup" aria-label="Format" sx={{
          flex: { xs: 'none', md: '0 0 300px' }, borderRight: 1, borderRightWidth: { xs: 0, md: 1 }, borderBottom: 1, borderBottomWidth: { xs: 1, md: 0 }, borderColor: 'divider', p: '8px', display: 'flex', flexDirection: 'column', gap: '2px',
          bgcolor: 'background.inspector', boxSizing: { xs: 'border-box', md: 'content-box' },
        }}>
          <Box component="span" sx={{ ...SEC, p: '6px 10px 4px' }}>Format</Box>
          {formats.map((f) => {
            const on = f.id === format?.id;
            const mark = MARK[f.status] || MARK.coming_soon;
            return (
              <Box key={f.id} role="radio" aria-checked={on} tabIndex={0} onClick={() => choose(f)}
                   onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') choose(f); }}
                   sx={{
                     display: 'flex', alignItems: 'center', gap: '10px', p: '7px 10px', borderRadius: '7px', cursor: 'pointer',
                     bgcolor: on ? 'background.accentTint' : 'transparent', opacity: f.status === 'supported' ? 1 : 0.55,
                   }}>
                <Box component="span" aria-hidden sx={{
                  width: 14, height: 14, borderRadius: '50%', boxSizing: 'border-box', flexShrink: 0,
                  border: on ? '4px solid' : '1px solid', borderColor: on ? 'primary.main' : 'line.frame',
                }} />
                <Box sx={{ display: 'flex', flexDirection: 'column', flexGrow: 1 }}>
                  <Box component="span" sx={{ fontSize: 13, fontWeight: on ? 600 : 400 }}>{f.label}</Box>
                  <Box component="span" sx={{ fontSize: 12, color: mark.color }}>{mark.mark} {statusText(f)}</Box>
                </Box>
              </Box>
            );
          })}
        </Box>
        <Box sx={{ flexGrow: 1, p: '14px 18px', display: 'flex', flexDirection: 'column', gap: '14px', minWidth: 0 }}>
          <Box component="span" sx={{ fontSize: 13, fontWeight: 600 }}>{`${format?.label} options`}</Box>
          {format && <FormatOptions key={format.id} format={format} values={values} setValues={setValues} />}
          {notice && <Alert severity={notice.severity}>{notice.text}</Alert>}
        </Box>
      </Box>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px', p: '12px 20px', borderTop: 1, borderColor: 'divider', bgcolor: 'background.inspector' }}>
        <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>
          {format?.default_artifact_name ? `Saved to Artifacts as ${format.default_artifact_name}` : 'Saved to Artifacts'}
        </Box>
        <Box sx={{ flexGrow: 1 }} />
        <Button variant="outlined" onClick={onClose}>Cancel</Button>
        <Can action="write" what="export a model"><Button variant="contained" disabled={!canExport} onClick={run}>Export</Button></Can>
      </Box>
    </Box>
  );
}

// The design opens Export as a dialog over the model's page.
export default function Export() {
  const { modelName, version } = useParams();
  const navigate = useNavigate();
  const loader = useCallback(() => getExportFormats(modelName, version), [modelName, version]);
  const { data, error } = useApiData(loader);
  const close = () => navigate(`/models/${encodeURIComponent(modelName)}?version=${version}`);
  return (
    <>
      <Models />
      <Dialog open onClose={close} maxWidth={false} aria-label="Export model"
              slotProps={{
                backdrop: { sx: { bgcolor: 'rgba(30,30,35,0.28)' } },
                paper: { sx: { bgcolor: 'transparent', boxShadow: 'none', border: 0, m: 0, mt: { xs: '16px', sm: '70px' }, maxHeight: { xs: 'calc(100% - 32px)', sm: 'calc(100% - 86px)' }, alignSelf: 'flex-start', overflow: 'visible', maxWidth: '92%', width: 722 } },
              }}>
        {error && <Alert severity="error">{error}</Alert>}
        {data && <ExportDialog name={modelName} version={Number(version)} data={data} onClose={close} />}
      </Dialog>
    </>
  );
}
