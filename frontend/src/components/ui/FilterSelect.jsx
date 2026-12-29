// One filter of a filter bar: a small labelled select over { id, label } options, with an optional "all" entry ('').
// `variant="inline"` is the designs' filter chip: a 26 px control with the label in grey before the value.
import { Box, MenuItem, TextField } from '@mui/material';
import { compactInputSx } from './compactStyles';
import SelectCaret from './SelectCaret';

export default function FilterSelect({ label, value, onChange, options, allLabel, minWidth = 160, variant = 'default' }) {
  if (variant === 'inline') {
    const text = (v) => (v === '' ? allLabel : options.find((o) => o.id === v)?.label ?? v);
    return (
      <TextField
        select size="small" value={value} onChange={(e) => onChange(e.target.value)} sx={{ minWidth, ...compactInputSx }}
        slotProps={{
          htmlInput: { 'aria-label': label },
          select: {
            displayEmpty: true,
            IconComponent: SelectCaret,
            renderValue: (v) => (
              <Box component="span" sx={{ display: 'flex', gap: '6px', alignItems: 'baseline' }}>
                <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>{label}</Box>
                <span>{text(v)}</span>
              </Box>
            ),
          },
        }}
      >
        {allLabel && <MenuItem value="" sx={{ fontSize: 12 }}>{allLabel}</MenuItem>}
        {options.map((o) => <MenuItem key={o.id} value={o.id} sx={{ fontSize: 12 }}>{o.label}</MenuItem>)}
      </TextField>
    );
  }
  return (
    <TextField select size="small" label={label} value={value} onChange={(e) => onChange(e.target.value)} sx={{ minWidth }}
      slotProps={{ inputLabel: { shrink: true }, select: { displayEmpty: true } }}
    >
      {allLabel && <MenuItem value="">{allLabel}</MenuItem>}
      {options.map((o) => <MenuItem key={o.id} value={o.id}>{o.label}</MenuItem>)}
    </TextField>
  );
}
