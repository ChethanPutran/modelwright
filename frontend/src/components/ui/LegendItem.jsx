// A legend entry for a chart or bar: a small coloured mark and its label. `shape`: 'dot' or 'square'.
// `labelColor` and `dotSize` / `gap` (px) restyle it where a design draws a 7 px dot with dark text.
import { Box } from '@mui/material';

export default function LegendItem({ color, label, shape = 'dot', labelColor = 'text.secondary', dotSize = 8, gap = 0.5 }) {
  return (
    <Box component="span" sx={{ display: 'inline-flex', alignItems: 'center', gap, fontSize: 12, color: labelColor }}>
      <Box component="span" aria-hidden sx={{ width: dotSize, height: dotSize, borderRadius: shape === 'dot' ? '50%' : '2px', bgcolor: color, flexShrink: 0 }} />
      {label}
    </Box>
  );
}
