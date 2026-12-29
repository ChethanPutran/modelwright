// A small square badge with a short code ('HF', 'S3') for a provider or source; its colour is `color` (a brand colour
// from the API) or follows from the key.
import { Box } from '@mui/material';
import { textOn } from '../accents.js';

const COLORS = ['#E0A100', '#E07A00', '#20A0E0', '#8E44AD', '#28A745', '#4285F4', '#636366'];

const colorOf = (key) => COLORS[[...String(key)].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7) % COLORS.length];

export default function SourceBadge({ code, colorKey, color, size = 22 }) {
  const fill = color || colorOf(colorKey ?? code);
  return (
    <Box
      component="span"
      aria-hidden
      sx={{
        width: size, height: size, flexShrink: 0, borderRadius: '5px', bgcolor: fill, color: textOn(fill),
        fontSize: 11, fontWeight: 700, display: 'inline-flex', alignItems: 'center', justifyContent: 'center',
      }}
    >
      {code}
    </Box>
  );
}
