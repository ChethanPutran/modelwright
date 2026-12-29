// A compact form for fields described by the backend in the stage-catalog field schema
// ({ key, label, type, options, default, min, max, step, help }), as the data-step and automation catalogs serve them.
// Values not set yet show the field's default. `optionsFor(field)` may supply options for a select the backend
// leaves open (e.g. a dataset picker filled from GET /datasets).
// variant 'compact' is the designs' inspector form: a small grey label above a 26 px input. `valueLabels` (by key) is
// the backend's display text of a value: the name of a selected id the options do not list, or a text value in words
// (shown until the field is focused).
// variant 'inspector' is the pipeline inspectors' form (DataPipeline design): a semibold grey label above the control,
// a pill switcher for a choice of up to three, a switch with its value for a 'probability', and a bar with a small
// value box for a ranged slider.
// The standard variant also draws the create forms' types (GET /<area>/forms/create): 'multiselect' (several of the
// options), 'tags' (a free list of strings) and 'rows' (a list of objects, one line of `item_fields` each).
import { useState } from 'react';
import {
  Autocomplete, Box, Button, Chip, FormControlLabel, IconButton, InputBase, MenuItem, Select, Slider, Stack, Switch, TextField, Typography,
} from '@mui/material';
import { Add as AddIcon, Close as CloseIcon } from '@mui/icons-material';
import SegmentedControl from './SegmentedControl';
import ToggleSwitch from './ToggleSwitch';
import { fieldLabelSx } from './compactStyles';
import { applies } from './formValues';

const COMPACT_INPUT = {
  height: 28, fontSize: 12, borderRadius: '5px', border: 1, borderColor: 'line.frame', bgcolor: 'background.paper',
  px: 1, '& input': { p: 0 }, '& .MuiSelect-select': { p: '0 !important', display: 'flex', alignItems: 'center', lineHeight: 'normal' },
  '& fieldset': { display: 'none' },
};

// The design's inputs draw no dropdown arrow.
const NoIcon = () => null;

const FieldLabel = ({ label, strong }) => (
  <Typography sx={{ ...(strong ? fieldLabelSx : { fontSize: 12, color: 'text.secondary' }), lineHeight: 'normal' }}>{label}</Typography>
);

function CompactField({ field, current, options, valueLabel, onChange, disabled, strongLabel = false }) {
  const [focused, setFocused] = useState(false);
  let control;
  let caption = null; // a text value's words (a cron schedule's "Every day at 01:00 UTC"), wrapped under its input
  if (field.type === 'select') {
    const known = options.some((o) => o.value === current);
    control = (
      <Select size="small" variant="standard" disableUnderline IconComponent={NoIcon} value={known || valueLabel ? current : ''} disabled={disabled}
        onChange={(e) => onChange(e.target.value)} inputProps={{ 'aria-label': field.label }} sx={COMPACT_INPUT}
        renderValue={(v) => options.find((o) => o.value === v)?.label ?? valueLabel ?? String(v)}>
        {!known && valueLabel && <MenuItem value={current}>{valueLabel}</MenuItem>}
        {options.map((o) => <MenuItem key={String(o.value)} value={o.value} disabled={o.disabled}>{o.label}</MenuItem>)}
      </Select>
    );
  } else {
    const numeric = field.type === 'number' || field.type === 'slider';
    // A number's label stands in for it until focused; a text value stays as typed, its words under it, unclipped.
    const inline = numeric ? valueLabel : null;
    caption = numeric ? null : valueLabel;
    control = (
      <InputBase
        type={numeric && (focused || !inline) ? 'number' : 'text'}
        multiline={field.type === 'textarea'}
        minRows={field.type === 'textarea' ? field.rows || 3 : undefined}
        value={!focused && inline ? inline : current}
        disabled={disabled}
        onFocus={() => setFocused(true)}
        onBlur={() => setFocused(false)}
        onChange={(e) => onChange(numeric && e.target.value !== '' ? Number(e.target.value) : e.target.value)}
        inputProps={{ 'aria-label': field.label, min: field.min, max: field.max, step: field.step }}
        sx={field.type === 'textarea' ? { ...COMPACT_INPUT, height: 'auto', py: '5px' } : COMPACT_INPUT}
      />
    );
  }
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
      <FieldLabel label={field.label} strong={strongLabel} />
      {control}
      {caption && <Typography sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 'normal' }}>{caption}</Typography>}
    </Box>
  );
}

// The design's slider: a 4 px bar filled in the accent up to the value, and the value in a small box beside it.
const BAR_SX = {
  flexGrow: 1, height: 4, p: '0 !important', borderRadius: '2px',
  '& .MuiSlider-rail': { bgcolor: 'control', opacity: 1 },
  '& .MuiSlider-track': { border: 0, borderRadius: '2px 0 0 2px' },
  '& .MuiSlider-thumb': { width: 12, height: 12, opacity: 0, '&:hover, &.Mui-focusVisible, &.Mui-active': { opacity: 1 } },
};

function InspectorField({ field, current, options, onChange, disabled }) {
  let control = null;
  if (field.type === 'select' && options.length > 0 && options.length <= 3) {
    control = (
      <SegmentedControl variant="pill" ariaLabel={field.label} value={current} sx={{ display: 'flex' }}
        options={options.map((o) => ({ id: o.value, label: o.label, disabled: disabled || o.disabled }))} onChange={onChange} />
    );
  } else if (field.type === 'probability') {
    const p = Number(current) || 0;
    control = (
      <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
        <ToggleSwitch checked={p > 0} disabled={disabled} label={field.label} onChange={(on) => onChange(on ? field.default || 0.5 : 0)} />
        <Typography sx={{ fontSize: 12, lineHeight: 'normal' }}>{`p = ${p}`}</Typography>
      </Box>
    );
  } else if (field.type === 'slider' && typeof field.min === 'number' && typeof field.max === 'number') {
    control = (
      <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
        <Slider size="small" min={field.min} max={field.max} step={field.step ?? 1} value={Number(current) || 0}
          disabled={disabled} onChange={(_, v) => onChange(v)} aria-label={field.label} sx={BAR_SX} />
        <InputBase type="number" value={current} disabled={disabled}
          onChange={(e) => onChange(e.target.value === '' ? '' : Number(e.target.value))}
          inputProps={{ 'aria-label': `${field.label} value`, min: field.min, max: field.max, step: field.step }}
          sx={{ ...COMPACT_INPUT, width: 52, flexShrink: 0 }} />
      </Box>
    );
  }
  if (!control) {
    return <CompactField field={field} current={current} options={options} onChange={onChange} disabled={disabled} strongLabel />;
  }
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
      <FieldLabel label={field.label} strong />
      {control}
    </Box>
  );
}

const optionList = (field, optionsFor) => {
  const raw = (optionsFor && optionsFor(field)) || field.options || [];
  return raw.map((o) => (typeof o === 'object' ? { value: o.value ?? o.id, label: o.label ?? o.name ?? String(o.value ?? o.id), disabled: o.disabled } : { value: o, label: String(o) }));
};

const rowDefaults = (itemFields) => Object.fromEntries(
  (itemFields || []).filter((f) => f.default !== undefined && f.default !== null).map((f) => [f.key, f.default]),
);

// A list of objects: one line of fields per row, a remove button on each, Add below.
function RowsField({ field, rows, onChange, optionsFor, disabled }) {
  const items = Array.isArray(rows) ? rows : [];
  const columns = field.item_fields || [];
  const setRow = (i, row) => onChange(items.map((r, j) => (j === i ? row : r)));
  return (
    <Stack spacing={1}>
      <Typography variant="body2" sx={{ fontWeight: 600 }}>{field.label}{field.required ? ' *' : ''}</Typography>
      {field.help && <Typography variant="caption" sx={{
        color: "text.secondary"
      }}>{field.help}</Typography>}
      {items.map((row, i) => (
        // Rows have no id; they are edited in place, so the index is their key.
        <Box key={i} role="group" aria-label={`${field.label} ${i + 1}`}
          sx={{ display: 'grid', gridTemplateColumns: `${columns.map((c) => (c.type === 'tags' ? 'minmax(0, 2fr)' : 'minmax(0, 1fr)')).join(' ')} auto`, gap: 1, alignItems: 'start' }}>
          {columns.map((c) => (
            <Field key={c.key} field={c} value={row?.[c.key]} optionsFor={optionsFor} disabled={disabled} variant="standard"
                   onChange={(v) => setRow(i, { ...row, [c.key]: v })} />
          ))}
          <IconButton size="small" aria-label={`Remove ${field.label} ${i + 1}`} disabled={disabled}
            onClick={() => onChange(items.filter((_, j) => j !== i))}><CloseIcon fontSize="small" /></IconButton>
        </Box>
      ))}
      <Box>
        <Button size="small" startIcon={<AddIcon />} disabled={disabled}
          onClick={() => onChange([...items, rowDefaults(columns)])}>Add</Button>
      </Box>
    </Stack>
  );
}

function Field({ field, value, onChange, optionsFor, disabled, variant, valueLabel }) {
  const current = value === undefined || value === null ? field.default ?? '' : value;
  if (variant === 'inspector' && !['boolean', 'checkbox'].includes(field.type)) {
    return <InspectorField field={field} current={current} options={optionList(field, optionsFor)} onChange={onChange} disabled={disabled} />;
  }
  if (variant === 'compact' && !['boolean', 'checkbox'].includes(field.type) && !(field.type === 'slider' && typeof field.min === 'number')) {
    return <CompactField field={field} current={current} options={optionList(field, optionsFor)} valueLabel={valueLabel} onChange={onChange} disabled={disabled} />;
  }
  const common = {
    size: 'small', fullWidth: true, label: field.label, disabled, required: Boolean(field.required), helperText: field.help || field.description,
  };
  if (field.type === 'rows') {
    return <RowsField field={field} rows={value ?? field.default} onChange={onChange} optionsFor={optionsFor} disabled={disabled} />;
  }
  if (field.type === 'tags') {
    return (
      <Autocomplete multiple freeSolo size="small" options={[]} disabled={disabled} value={Array.isArray(current) ? current : []}
        onChange={(_, v) => onChange(v.map((t) => String(t).trim()).filter(Boolean))}
        renderValue={(tags, getItemProps) => tags.map((t, i) => { const { key, ...tagProps } = getItemProps({ index: i }); return <Chip key={key} size="small" label={t} {...tagProps} />; })}
        renderInput={(params) => <TextField {...params} {...common} placeholder="Type, then Enter" />} />
    );
  }
  if (field.type === 'multiselect') {
    const options = optionList(field, optionsFor);
    const chosen = Array.isArray(current) ? current : [];
    return (
      <TextField select {...common} value={chosen} onChange={(e) => onChange(e.target.value)}
        slotProps={{ select: { multiple: true, renderValue: (v) => options.filter((o) => v.includes(o.value)).map((o) => o.label).join(', ') } }}>
        {options.map((o) => <MenuItem key={String(o.value)} value={o.value} disabled={o.disabled}>{o.label}</MenuItem>)}
      </TextField>
    );
  }
  if (field.type === 'boolean' || field.type === 'checkbox') {
    return (
      <FormControlLabel
        control={<Switch size="small" checked={Boolean(current)} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />}
        label={<Typography variant="body2">{field.label}</Typography>}
      />
    );
  }
  if (field.type === 'select') {
    const options = optionList(field, optionsFor);
    return (
      <TextField select {...common} value={options.some((o) => o.value === current) ? current : ''} onChange={(e) => onChange(e.target.value)}>
        {options.length === 0 && <MenuItem disabled value="">No options</MenuItem>}
        {options.map((o) => <MenuItem key={String(o.value)} value={o.value} disabled={o.disabled}>{o.label}</MenuItem>)}
      </TextField>
    );
  }
  if (field.type === 'slider' && typeof field.min === 'number' && typeof field.max === 'number') {
    return (
      <Stack spacing={0.25}>
        <Typography variant="caption">{field.label}: {String(current)}</Typography>
        <Slider size="small" min={field.min} max={field.max} step={field.step ?? 1} value={Number(current) || 0}
                disabled={disabled} onChange={(_, v) => onChange(v)} aria-label={field.label} />
      </Stack>
    );
  }
  const numeric = field.type === 'number' || field.type === 'slider';
  return (
    <TextField
      {...common}
      type={numeric ? 'number' : 'text'}
      multiline={field.type === 'textarea'}
      minRows={field.type === 'textarea' ? field.rows || 3 : undefined}
      value={current}
      onChange={(e) => onChange(numeric && e.target.value !== '' ? Number(e.target.value) : e.target.value)}
      slotProps={{ htmlInput: { min: field.min, max: field.max, step: field.step } }}
    />
  );
}

// `renderField(field, value, onChange)` may draw a field itself (returning a node) or leave it to the form (null).
export default function SchemaFields({ fields, values, onChange, optionsFor, disabled, variant = 'standard', valueLabels, renderField }) {
  if (!fields?.length) return null;
  return (
    <Stack spacing={{ compact: 1, inspector: '12px' }[variant] ?? 1.5}>
      {fields.filter((f) => applies(f, values)).map((f) => {
        const change = (v) => onChange({ ...(values || {}), [f.key]: v });
        const custom = renderField ? renderField(f, values?.[f.key], change) : null;
        return custom ? <Box key={f.key}>{custom}</Box> : (
          <Field key={f.key} field={f} value={values?.[f.key]} optionsFor={optionsFor} disabled={disabled}
                 variant={variant} valueLabel={valueLabels?.[f.key]} onChange={change} />
        );
      })}
    </Stack>
  );
}
