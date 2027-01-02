// The fields of one stage from the stage catalog (GET /pipelines/stages) as a compact form outside the pipeline
// builder: artifact fields pick a stored artifact of an accepted kind (`stage_kinds`, from /pipelines/artifacts) (or take a typed path), numbers and text use the catalog's defaults.
import { Autocomplete, FormControlLabel, MenuItem, Stack, Switch, TextField } from '@mui/material';
import { fieldKey, fieldLabel } from './catalogFields';

export default function CatalogFieldForm({ fields, values, onChange, artifacts = [] }) {
  const set = (key, value) => onChange({ ...values, [key]: value });
  return (
    <Stack spacing={1.75}>
      {fields.map((field) => {
        const f = { ...field, key: fieldKey(field), label: fieldLabel(field) };
        if (f.type === 'artifact') {
          const options = artifacts
            .filter((a) => !f.accept?.length || (a.stage_kinds || [a.kind]).some((k) => f.accept.includes(k)))
            .map((a) => a.uri);
          return (
            <Autocomplete key={f.key} freeSolo size="small" options={[...new Set(options)]} value={values[f.key] || ''}
                          onInputChange={(_, v) => set(f.key, v)}
                          renderInput={(params) => <TextField {...params} label={f.label} helperText={f.helperText} />} />
          );
        }
        if (f.type === 'boolean' || f.type === 'checkbox') {
          return (
            <FormControlLabel key={f.key} label={f.label} sx={{ '& .MuiFormControlLabel-label': { fontSize: 12 } }}
                              control={<Switch size="small" checked={Boolean(values[f.key])} onChange={(e) => set(f.key, e.target.checked)} />} />
          );
        }
        if (f.type === 'select') {
          return (
            <TextField key={f.key} select size="small" label={f.label} helperText={f.helperText} value={values[f.key] ?? ''}
                       onChange={(e) => set(f.key, e.target.value)}>
              {(f.options || []).map((o) => (
                <MenuItem key={String(o.value)} value={o.value} disabled={o.disabled}>{o.label}{o.note ? ` (${o.note})` : ''}</MenuItem>
              ))}
            </TextField>
          );
        }
        if (f.type === 'multiselect') {
          const options = f.options || [];
          return (
            <Autocomplete key={f.key} multiple size="small" options={options.map((o) => o.value)} value={values[f.key] || []}
                          getOptionLabel={(v) => options.find((o) => o.value === v)?.label ?? String(v)}
                          onChange={(_, v) => set(f.key, v)}
                          renderInput={(params) => <TextField {...params} label={f.label} helperText={f.helperText} />} />
          );
        }
        if (f.suggestions) {
          return (
            <Autocomplete key={f.key} freeSolo size="small" options={f.suggestions.map((s) => s.value)} value={values[f.key] || ''}
                          onInputChange={(_, v) => set(f.key, v)}
                          renderInput={(params) => <TextField {...params} label={f.label} helperText={f.helperText} />} />
          );
        }
        if (f.type === 'number') {
          return (
            <TextField key={f.key} size="small" type="number" label={f.label} helperText={f.helperText}
                       value={values[f.key] ?? ''} slotProps={{ htmlInput: { min: f.min ?? undefined, max: f.max ?? undefined, step: f.step ?? 'any' } }}
                       onChange={(e) => set(f.key, e.target.value === '' ? null : Number(e.target.value))} />
          );
        }
        return (
          <TextField key={f.key} size="small" label={f.label} helperText={f.helperText} value={values[f.key] ?? ''}
                     multiline={f.type === 'textarea'} minRows={f.type === 'textarea' ? f.rows || 3 : undefined}
                     onChange={(e) => set(f.key, e.target.value)} />
        );
      })}
    </Stack>
  );
}
