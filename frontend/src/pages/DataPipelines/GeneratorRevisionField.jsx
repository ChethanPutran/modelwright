// The Generator step's Revision (D25 §9.6): the pinned revision of the picked generator (0 follows the latest), a hint
// when a newer revision exists, and a link to the generator.
import { Box, Button, TextField, Typography } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';

export default function GeneratorRevisionField({ field, value, onChange, generator }) {
  const pinned = Number(value || 0);
  const newer = generator && pinned > 0 && generator.revision > pinned;
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
      <TextField size="small" type="number" label={field.label} value={pinned} onChange={(e) => onChange(e.target.value === '' ? 0 : Number(e.target.value))}
        helperText={pinned ? `Pinned to r${pinned}` : 'Follows the latest revision'} slotProps={{ htmlInput: { min: 0 } }} />
      {newer && (
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
          <Typography sx={{ fontSize: 11, color: 'warning.main' }}>{`Newer: r${generator.revision}`}</Typography>
          <Button size="small" onClick={() => onChange(generator.revision)}>Use latest</Button>
        </Box>
      )}
      {generator && <RouterLink to={`/data-generators/${encodeURIComponent(generator.id)}`} style={{ fontSize: 12 }}>Open generator</RouterLink>}
    </Box>
  );
}
