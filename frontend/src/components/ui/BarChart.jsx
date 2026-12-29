// A simple vertical bar chart in SVG, one bar per series in each category, with a <title> tooltip per bar.
// categories: [label]; series: [{ label, color (theme path), values: [number], display?: [string] }].
// Optional, for the designs' charts: `width`/`vbHeight` (viewBox), `bottomPad`, `baseline` ([x1, x2]), `slot` and
// `firstCenter` (category spacing), `barWidth`, `barGap`, `rx`, `unitPx` (pixels per value unit instead of fitting the
// largest value), `valueLabels` (one label per category above the last series' bar, '' for none) and `labelY` (the
// category labels' baseline in viewBox units).
import { Box, Typography } from '@mui/material';
import { useTheme } from '@mui/material/styles';

const paletteColor = (theme, path) => path.split('.').reduce((o, k) => o?.[k], theme.palette) || path;

export default function BarChart({
  categories = [], series = [], ariaLabel, showValues = true, height = 190, width = 420, vbHeight = 190, bottomPad = 22,
  baseline, slot: slotWidth, firstCenter, barWidth, barGap = 2, rx = 3, unitPx, valueLabels, labelY,
}) {
  const theme = useTheme();
  const W = width;
  const H = vbHeight;
  const top = 16;
  const max = Math.max(0, ...series.flatMap((s) => s.values || []));
  if (!categories.length || !max) return (
    <Typography variant="body2" sx={{
      color: "text.secondary"
    }}>Nothing to show yet.</Typography>
  );
  const slot = slotWidth || (W - 20) / categories.length;
  const center = (i) => (firstCenter !== undefined ? firstCenter + slot * i : 10 + slot * (i + 0.5));
  const barW = barWidth || Math.min(44, (slot * 0.7) / series.length);
  const h = (v) => (unitPx ? v * unitPx : (v / max) * (H - bottomPad - top));
  const base = H - bottomPad;
  const [x1, x2] = baseline || [10, W - 10];
  const muted = theme.palette.text.secondary;
  return (
    <Box component="svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={ariaLabel} sx={{ width: '100%', height }}>
      <line x1={x1} y1={base} x2={x2} y2={base} stroke={baseline ? theme.palette.control : theme.palette.divider} />
      {categories.map((c, i) => {
        const cx = center(i);
        const start = cx - (barW * series.length + barGap * (series.length - 1)) / 2;
        return (
          <g key={c}>
            {series.map((s, k) => {
              const v = s.values[i] || 0;
              const bx = start + k * (barW + barGap);
              const label = s.display?.[i] ?? v.toLocaleString();
              return (
                <g key={s.label}>
                  <rect x={bx} y={base - h(v)} width={barW} height={h(v)} rx={rx} fill={paletteColor(theme, s.color)}>
                    <title>{`${c}${series.length > 1 ? `, ${s.label}` : ''}: ${label}`}</title>
                  </rect>
                  {showValues && series.length === 1 && !valueLabels && (
                    <text x={bx + barW / 2} y={base - h(v) - 4} textAnchor="middle" fontSize="10" fill={theme.palette.text.primary}>{label}</text>
                  )}
                  {valueLabels?.[i] && k === series.length - 1 && (
                    <text x={cx} y={base - h(v) - 5} textAnchor="middle" fontSize="10" fill={theme.palette.text.primary}>{valueLabels[i]}</text>
                  )}
                </g>
              );
            })}
            <text x={cx} y={labelY ?? H - (baseline ? 8 : 6)} textAnchor="middle" fontSize="10" fill={muted}>{c}</text>
          </g>
        );
      })}
    </Box>
  );
}
