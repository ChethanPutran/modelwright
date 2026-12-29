// Horizontal bars with a label and a figure per row, and an optional dashed baseline (e.g. a starter result).
// `items` = [{ key, label, value, display, tip }]; bars run from `min` (default 0) to `max` (default the largest value).
// `look="design"` draws the classroom design's SVG ranking: 70 px right-aligned names, 16 px rounded bars every 27 px,
// the figure after each bar and a dashed baseline labelled underneath.
import { Box, Tooltip, Typography, useTheme } from '@mui/material';

const LABEL = 118;
const FIGURE = 44;
const GAP = 8;

function DesignBars({ items, frac, baseline, ariaLabel }) {
  const theme = useTheme();
  const muted = theme.palette.text.secondary;
  const LEFT = 76;
  const SPAN = 230;
  const rowsHeight = 6 + items.length * 27;
  const height = rowsHeight + (baseline ? 24 : 0);
  const bx = baseline ? LEFT + frac(baseline.value) * SPAN : 0;
  return (
    <svg viewBox={`0 0 360 ${height}`} style={{ width: '100%', height, display: 'block' }} role="img" aria-label={ariaLabel}>
      {items.map((item, i) => {
        const w = frac(item.value) * SPAN;
        return (
          <g key={item.key}>
            <text x="70" y={18 + i * 27} textAnchor="end" fontSize="12" fill={theme.palette.text.primary}>{item.label}</text>
            <rect x={LEFT} y={6 + i * 27} width={Math.max(w, 2)} height="16" rx="4" fill={theme.palette.primary.main}>
              <title>{item.tip || ''}</title>
            </rect>
            <text x={LEFT + w + 5} y={18 + i * 27} fontSize="12" fill={muted}>{item.display ?? item.value}</text>
          </g>
        );
      })}
      {baseline && (
        <>
          <line x1={bx} y1="4" x2={bx} y2={rowsHeight - 4} stroke={muted} strokeWidth="1.2" strokeDasharray="4 3" />
          <text x={bx} y={rowsHeight + 14} textAnchor="middle" fontSize="12" fill={muted}>{baseline.label}</text>
        </>
      )}
    </svg>
  );
}

export default function HorizontalBars({ items, min = 0, max, baseline, color = 'primary.main', ariaLabel, gap = 0.75, look = 'default' }) {
  const top = max ?? Math.max(...items.map((i) => i.value), min + 1);
  const frac = (v) => Math.max(0, Math.min(1, (v - min) / ((top - min) || 1)));
  if (look === 'design') return <DesignBars items={items} frac={frac} baseline={baseline} ariaLabel={ariaLabel} />;
  const track = `(100% - ${LABEL + FIGURE + 2 * GAP}px)`;
  return (
    <Box role="img" aria-label={ariaLabel} sx={{ position: 'relative', display: 'flex', flexDirection: 'column', gap, pb: baseline ? 2.5 : 0 }}>
      {items.map((item) => (
        <Tooltip key={item.key} title={item.tip || ''} placement="top">
          <Box sx={{ display: 'flex', alignItems: 'center', gap: `${GAP}px`, fontSize: 12 }}>
            <Typography component="span" noWrap sx={{ width: LABEL, flexShrink: 0, fontSize: 12 }}>{item.label}</Typography>
            <Box sx={{ flexGrow: 1, height: 12 }}>
              <Box sx={{ width: `${frac(item.value) * 100}%`, minWidth: 2, height: 12, borderRadius: '0 4px 4px 0', bgcolor: color }} />
            </Box>
            <Typography component="span" sx={{ width: FIGURE, flexShrink: 0, textAlign: 'right', fontSize: 12, fontVariantNumeric: 'tabular-nums' }}>
              {item.display ?? item.value}
            </Typography>
          </Box>
        </Tooltip>
      ))}
      {baseline && (
        <Box
          aria-hidden
          sx={{
            position: 'absolute', top: 0, bottom: 0, left: `calc(${LABEL + GAP}px + ${track} * ${frac(baseline.value)})`,
            borderLeft: '1px dashed', borderColor: 'text.secondary',
          }}
        >
          <Typography component="span" sx={{ position: 'absolute', bottom: 0, transform: 'translateX(-50%)', fontSize: 12, color: 'text.secondary', whiteSpace: 'nowrap' }}>
            {baseline.label}
          </Typography>
        </Box>
      )}
    </Box>
  );
}
