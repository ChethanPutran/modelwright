// "Rotate every (days)": the secret's own rotation policy. Empty follows the project default. Shared by the add form
// (compact: the design's label above a 26 px control) and the edit dialog.
import { Box, TextField, Typography } from '@mui/material';
import { compactInputSx, fieldLabelSx } from '../../components/ui/compactStyles';
import { MAX_ROTATION_DAYS, rotationValid } from './rotation';

export default function RotationField({ value, onChange, compact = false }) {
  const invalid = !rotationValid(value);
  const field = (
    <TextField
      id="secret-rotation" size="small" label={compact ? undefined : 'Rotate every (days)'} value={value ?? ''}
      placeholder="Project default" sx={compact ? compactInputSx : undefined} error={invalid}
      helperText={invalid ? `Whole days from 1 to ${MAX_ROTATION_DAYS}` : 'You are reminded when it is due. Leave empty for the project default.'}
      slotProps={{ htmlInput: { inputMode: 'numeric', 'aria-label': 'Rotate every (days)' } }}
      onChange={(e) => onChange(e.target.value.trim())}
    />
  );
  if (!compact) return field;
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
      <Typography component="label" htmlFor="secret-rotation" sx={fieldLabelSx}>Rotate every (days)</Typography>
      {field}
    </Box>
  );
}
