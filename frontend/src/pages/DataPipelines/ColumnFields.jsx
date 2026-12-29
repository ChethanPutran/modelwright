// Settings fields that name columns of the data reaching a step (a field the backend marks with `columns`:
// 'one' a column, 'many' a comma-separated list, 'renames' old:new pairs). The choices are the columns that come out
// of the previous steps (POST /data-pipelines/columns); until they are known the fields take typed text.
import { Autocomplete, Box, Button, IconButton, InputBase, Typography } from '@mui/material';
import { Add as AddIcon, Close as CloseIcon } from '@mui/icons-material';
import { fieldLabelSx } from '../../components/ui/compactStyles';
import { joinPairs, parsePairs, splitList } from './columnValues';

const BOX_SX = {
  fontSize: 12, borderRadius: '5px', border: 1, borderColor: 'line.frame', bgcolor: 'background.paper', px: 1, minHeight: 28,
  '& input': { p: 0 },
};

const describe = (c) => `${c.name} · ${c.dtype}${c.missing ? ` · ${c.missing} missing` : ''}`;

function ColumnInput({ label, columns, value, onChange, multiple, placeholder }) {
  const names = columns.map((c) => c.name);
  const byName = Object.fromEntries(columns.map((c) => [c.name, c]));
  return (
    <Autocomplete
      freeSolo multiple={multiple} size="small" options={names} value={value} autoHighlight
      onChange={(_, v) => onChange(v ?? '')}
      onInputChange={multiple ? undefined : (_, v, reason) => { if (reason === 'input') onChange(v); }}
      getOptionLabel={(n) => String(n)}
      renderOption={(props, n) => { const { key, ...rest } = props; return <li key={key} {...rest} style={{ fontSize: 12 }}>{byName[n] ? describe(byName[n]) : n}</li>; }}
      renderInput={(params) => (
        <InputBase ref={params.slotProps.input.ref} sx={BOX_SX} startAdornment={params.slotProps.input.startAdornment}
          inputProps={{ ...params.slotProps.htmlInput, 'aria-label': label, placeholder }} />
      )}
    />
  );
}

function RenameRows({ label, columns, value, onChange }) {
  const pairs = parsePairs(value);
  const set = (next) => onChange(joinPairs(next));
  const taken = new Set(pairs.map((p) => p.old));
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '6px' }} role="group" aria-label={label}>
      {pairs.map((p, i) => (
        // Pairs have no id; they are edited in place.
        <Box key={i} sx={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
          <Box sx={{ flex: 1, minWidth: 0 }}>
            <ColumnInput label={`Column ${i + 1}`} columns={columns.filter((c) => c.name === p.old || !taken.has(c.name))}
              value={p.old} onChange={(v) => set(pairs.map((q, j) => (j === i ? { ...q, old: v } : q)))} placeholder="column" />
          </Box>
          <Typography sx={{ fontSize: 12 }}>→</Typography>
          <InputBase value={p.new} placeholder="new name" inputProps={{ 'aria-label': `New name ${i + 1}` }}
            onChange={(e) => set(pairs.map((q, j) => (j === i ? { ...q, new: e.target.value } : q)))} sx={{ ...BOX_SX, flex: 1, minWidth: 0 }} />
          <IconButton size="small" aria-label={`Remove rename ${i + 1}`} onClick={() => set(pairs.filter((_, j) => j !== i))}><CloseIcon sx={{ fontSize: 14 }} /></IconButton>
        </Box>
      ))}
      <Box><Button size="small" startIcon={<AddIcon />} onClick={() => set([...pairs, { old: '', new: '' }])}>Add rename</Button></Box>
    </Box>
  );
}

/** One settings field marked `columns`, drawn with the columns that reach the step (`message` says why there are none). */
export default function ColumnField({ field, value, onChange, columns, message }) {
  const text = value ?? field.default ?? '';
  let control;
  if (field.columns === 'renames') control = <RenameRows label={field.label} columns={columns} value={text} onChange={onChange} />;
  else if (field.columns === 'many') {
    control = <ColumnInput label={field.label} columns={columns} multiple value={splitList(text)} onChange={(v) => onChange(v.join(', '))} placeholder="all columns" />;
  } else control = <ColumnInput label={field.label} columns={columns} value={String(text)} onChange={onChange} placeholder="column" />;
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
      <Typography sx={{ ...fieldLabelSx, lineHeight: 'normal' }}>{field.label}</Typography>
      {control}
      {message && !columns.length && <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>{message}</Typography>}
    </Box>
  );
}
