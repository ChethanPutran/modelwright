// The legend of a chart with two or more series: a dot and a label per series. Colours are theme paths.
import { Box } from '@mui/material';

export default function ChartLegend({ series }) {
  if (!series || series.length < 2) return null;
  return (
    <Box sx={{ display: 'flex', gap: 1.5, alignItems: 'center' }}>
      {series.map((s) => (
        <Box key={s.label} component="span" sx={{ display: 'inline-flex', alignItems: 'center', gap: '5px', fontSize: 12, lineHeight: 'normal' }}>
          <Box component="span" aria-hidden sx={{ width: 7, height: 7, borderRadius: '50%', bgcolor: s.color }} />
          {s.label}
        </Box>
      ))}
    </Box>
  );
}
