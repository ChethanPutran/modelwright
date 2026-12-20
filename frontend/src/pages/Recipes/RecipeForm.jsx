// A recipe's settings as the editor's form (GET /recipes/{id}/form): sections of labelled rows in two columns, each
// row a select, number, switch, segment or card choice with the hints the backend worked out for this recipe.
import { Box, ButtonBase, InputBase } from '@mui/material';
import useApiData from '../../hooks/useApiData';
import { apiService } from '../../services/api';
import ToggleSwitch from '../../components/ui/ToggleSwitch';
import SegmentedControl from '../../components/ui/SegmentedControl';
import { compactNumber } from '../../utils/format';

const hint = { fontSize: 11, color: 'text.secondary' };
// The designs' .inp: 26 px plus its border, 8 px side padding.
const fieldBox = {
  height: 28, border: 1, borderColor: 'line.frame', borderRadius: '5px', fontSize: 12, bgcolor: 'background.paper',
  boxSizing: 'border-box', color: 'text.primary',
};

function NumberInput({ field, value, onChange }) {
  const text = compactNumber(value, { decimals: field.decimals });
  return (
    <InputBase
      value={text}
      onChange={(e) => {
        const raw = e.target.value;
        const n = Number(raw);
        onChange(raw.trim() !== '' && Number.isFinite(n) ? n : raw);
      }}
      inputProps={{ 'aria-label': field.label }}
      sx={{ ...fieldBox, width: field.width ? field.width + 18 : 'auto', flexGrow: field.width ? 0 : 1, '& input': { p: '0 8px', height: 26 } }}
    />
  );
}

// Choices an API list supplies (field.options_url): the first array in the answer, each item's value and label by key.
const listOf = (data) => (Array.isArray(data) ? data : Object.values(data || {}).find(Array.isArray) || []);
function useChoices(field) {
  const url = field.options && field.options.length ? null : field.options_url;
  const loaded = useApiData(() => (url ? apiService.request(url) : null), url ? `recipe-choices|${url}` : null);
  if (!url) return { options: field.options || [], loading: false, error: null };
  const options = listOf(loaded.data).map((item) => ({
    value: item[field.options_value || 'id'], label: String(item[field.options_label || 'name'] ?? item[field.options_value || 'id']), available: true,
  }));
  return { options, loading: loaded.loading, error: loaded.error };
}

function MultiChoice({ field, value, onChange, options }) {
  const chosen = Array.isArray(value) ? value : [];
  const toggle = (v) => onChange(chosen.includes(v) ? chosen.filter((x) => x !== v) : [...chosen, v]);
  return (
    <Box role="group" aria-label={field.label} sx={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
      {options.map((o) => {
        const on = chosen.includes(o.value);
        return (
          <ButtonBase key={String(o.value)} aria-pressed={on} disabled={!o.available} onClick={() => toggle(o.value)}
            sx={{ ...fieldBox, px: '8px', fontFamily: 'inherit', borderColor: on ? 'primary.main' : 'line.frame', bgcolor: on ? 'background.tint' : 'background.paper', opacity: o.available ? 1 : 0.5 }}>
            {o.label}
          </ButtonBase>
        );
      })}
    </Box>
  );
}

function Control({ field, settings, set, columns }) {
  const value = settings[field.key];
  const { options, loading, error } = useChoices(field);
  const fromApi = Boolean(field.options_url) && !(field.options && field.options.length);
  switch (field.control) {
    case 'multiselect':
      return <MultiChoice field={field} value={value} options={options} onChange={(v) => set(field.key, v)} />;
    case 'select':
      return (
        <Box component="select" aria-label={field.label} value={value ?? ''} onChange={(e) => set(field.key, e.target.value)}
             sx={{ ...fieldBox, height: 26, flexGrow: 1, minWidth: 0, font: 'inherit', fontSize: 12 }}>
          {fromApi && <option value="">{loading ? 'Loading…' : error ? 'Could not load the choices' : options.length ? 'Choose…' : 'None available'}</option>}
          {options.map((o) => <option key={String(o.value)} value={o.value} disabled={!o.available}>{o.label}</option>)}
        </Box>
      );
    case 'picker':
      return (
        <Box component="select" aria-label={field.label} value={value ?? ''} onChange={(e) => set(field.key, e.target.value)}
             sx={{ ...fieldBox, flexGrow: 1, minWidth: 0, font: 'inherit', fontSize: 12, px: '8px', appearance: 'none', cursor: 'pointer' }}>
          {options.map((o) => <option key={String(o.value)} value={o.value} disabled={!o.available}>{o.label}</option>)}
        </Box>
      );
    case 'segmented':
      return (
        <SegmentedControl variant="pill" ariaLabel={field.label} value={value} onChange={(v) => set(field.key, v)}
                          options={options.map((o) => ({ id: o.value, label: o.label, disabled: !o.available }))} />
      );
    case 'switch':
      return <ToggleSwitch flat checked={value} label={field.label} onChange={(v) => set(field.key, v)} />;
    case 'text':
      if (field.columns && columns?.columns?.length) {
        // A setting that names a column of the recipe's dataset: its columns are suggested, any text is still accepted.
        const listId = `cols-${field.key}`;
        return (
          <>
            <InputBase value={value ?? ''} onChange={(e) => set(field.key, e.target.value)} inputProps={{ 'aria-label': field.label, list: listId }}
                       sx={{ ...fieldBox, flexGrow: 1, '& input': { p: '0 8px', height: 26 } }} />
            <datalist id={listId}>
              {columns.columns.map((c) => <option key={c.name} value={c.name}>{`${c.dtype}${c.missing ? ` · ${c.missing} missing` : ''}`}</option>)}
            </datalist>
          </>
        );
      }
      return (
        <InputBase value={value ?? ''} onChange={(e) => set(field.key, e.target.value)} inputProps={{ 'aria-label': field.label }}
                   sx={{ ...fieldBox, flexGrow: 1, '& input': { p: '0 8px', height: 26 } }} />
      );
    default:
      return <NumberInput field={field} value={value} onChange={(v) => set(field.key, v)} />;
  }
}

function Cards({ field, settings, set }) {
  const value = settings[field.key];
  return (
    <Box role="radiogroup" aria-label={field.label} sx={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
      {(field.options || []).map((o) => {
        const on = o.value === value;
        return (
          <ButtonBase
            key={String(o.value)} role="radio" aria-checked={on} disabled={!o.available} onClick={() => set(field.key, o.value)}
            sx={{
              flex: '1 1 140px', boxSizing: 'content-box', p: '9px 11px', borderRadius: '8px', border: on ? 2 : 1, fontFamily: 'inherit', lineHeight: 'normal',
              borderColor: on ? 'primary.main' : 'divider', bgcolor: on ? 'background.tint' : 'background.paper',
              opacity: o.available ? 1 : 0.5, display: 'flex', flexDirection: 'column', alignItems: 'flex-start', justifyContent: 'flex-start', gap: '2px', textAlign: 'left',
            }}
          >
            <Box component="span" sx={{ fontSize: 12, fontWeight: 600 }}>{o.label}</Box>
            {o.description && <Box component="span" sx={hint}>{o.description}</Box>}
          </ButtonBase>
        );
      })}
    </Box>
  );
}

/** The learning-rate schedule as a small curve (no axes), from the estimate's [[step, lr], ...]. */
function ScheduleCurve({ points }) {
  if (!points?.length) return null;
  const maxX = Math.max(...points.map((p) => p[0])) || 1;
  const maxY = Math.max(...points.map((p) => p[1])) || 1;
  const line = points.map(([x, y]) => `${((x / maxX) * 300).toFixed(1)},${(40 - (y / maxY) * 34).toFixed(1)}`).join(' ');
  return (
    <Box component="svg" viewBox="0 0 300 44" role="img" aria-label="Learning rate by step" sx={{ width: '100%', height: 44, display: 'block' }}>
      <Box component="line" x1="0" y1="40" x2="300" y2="40" sx={{ stroke: (t) => t.palette.divider }} />
      <Box component="polyline" points={line} sx={{ fill: 'none', stroke: (t) => t.palette.primary.main, strokeWidth: 2 }} />
    </Box>
  );
}

// `columns` ({ columns, message }) are the columns of the recipe's dataset, for the rows marked `columns`.
export default function RecipeForm({ sections, settings: saved, onChange, lrSchedule, columns }) {
  const set = (key, value) => onChange({ ...saved, [key]: value });
  // A setting the recipe leaves unset shows the stage default the backend sends with each row.
  const defaults = Object.fromEntries(sections.flatMap((sec) => sec.fields.filter((f) => f.default != null).map((f) => [f.key, f.default])));
  const settings = { ...defaults, ...saved };
  return (
    <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: '12px', alignContent: 'start' }}>
      {sections.map((sec) => (
        <Box key={sec.title} component="section" aria-label={sec.title}
             sx={{ border: 1, borderColor: 'divider', borderRadius: '10px', p: '12px 14px', display: 'flex', flexDirection: 'column', gap: '9px', gridColumn: sec.full_width ? '1 / -1' : undefined }}>
          <Box component="span" sx={{ fontSize: 11, fontWeight: 600, color: 'text.secondary' }}>{sec.title}</Box>
          {sec.fields.map((f) => (f.control === 'cards' ? <Cards key={f.key} field={f} settings={settings} set={set} /> : (
            <Box key={f.key} sx={{ display: 'flex', alignItems: 'center', gap: '10px', fontSize: 12 }}>
              <Box component="span" sx={{ flex: '0 0 118px', width: 118, color: 'text.secondary' }}>{f.label}</Box>
              {f.switch_key && <ToggleSwitch flat checked={settings[f.switch_key]} label={`${f.label} on`} onChange={(v) => set(f.switch_key, v)} />}
              {f.prefix && <Box component="span" sx={hint}>{f.prefix}</Box>}
              <Control field={f} settings={settings} set={set} columns={columns} />
              {f.suffix && <Box component="span" sx={hint}>{f.suffix}</Box>}
            </Box>
          )))}
          {sec.chart === 'lr_schedule' && <ScheduleCurve points={lrSchedule} />}
        </Box>
      ))}
    </Box>
  );
}
