// Vertical bars in SVG: a class balance (labelled bars with their values) or a histogram (touching bins with the
// range under the axis). Each bar has a tooltip. look="design": the designs' charts — a class balance with a value
// axis (gridlines every nice step) and 44 px round-topped bars in 82 px slots, or a histogram of round-topped bins over
// 400 px; 10 px labels.
import { useTheme } from '@mui/material';

const W = 600;

/** A bar with rounded top corners (radius up to 4) standing on the base line. */
const barPath = (x, w, top, base) => {
  const r = Math.min(4, (base - top) / 2, w / 2);
  return `M${x} ${base}V${top + r}Q${x} ${top} ${x + r} ${top}H${x + w - r}Q${x + w} ${top} ${x + w} ${top + r}V${base}Z`;
};

/** Gridline step for a value axis: the largest 1, 2 or 5 times a power of ten within a quarter of the largest value. */
const niceStep = (max) => {
  const raw = max / 4 || 1;
  const p = 10 ** Math.floor(Math.log10(raw));
  return [5, 2, 1].map((m) => m * p).find((s) => s <= raw);
};

function DesignBars({ bars, height, labelled, range, ariaLabel, theme }) {
  const text = theme.palette.text.secondary;
  const max = Math.max(1, ...bars.map((b) => b.value));
  if (labelled) {
    const Wd = 460;
    const step = niceStep(max);
    const top = Math.ceil(max / (step / 2)) * (step / 2);
    const base = height - 30;
    const y = (v) => base - (v / top) * (base - 15);
    const ticks = Array.from({ length: Math.floor(top / step) }, (_, i) => (i + 1) * step);
    return (
      <svg viewBox={`0 0 ${Wd} ${height}`} width="100%" height={height} role="img" aria-label={ariaLabel} style={{ display: 'block' }}>
        <line x1="40" y1={base} x2={Wd - 10} y2={base} stroke={theme.palette.line.control} />
        {ticks.map((g) => (
          <g key={g}>
            <line x1="40" y1={y(g)} x2={Wd - 10} y2={y(g)} stroke={theme.palette.gridline} />
            <text x="34" y={y(g) + 3} textAnchor="end" fontSize="12" fill={text}>{g.toLocaleString()}</text>
          </g>
        ))}
        {bars.map((b, i) => {
          const cx = 81 + i * 82;
          return (
            <g key={b.key ?? b.label ?? i}>
              <path d={barPath(cx - 22, 44, y(b.value), base)} fill={theme.palette.primary.main}><title>{b.tip}</title></path>
              <text x={cx} y={y(b.value) - 5} textAnchor="middle" fontSize="12" fill={theme.palette.text.primary}>{b.value.toLocaleString()}</text>
              <text x={cx} y={base + 16} textAnchor="middle" fontSize="12" fill={text}>{b.label}</text>
            </g>
          );
        })}
      </svg>
    );
  }
  const Wd = 420;
  const base = height - 20;
  const w = 400 / Math.max(bars.length, 1);
  return (
    <svg viewBox={`0 0 ${Wd} ${height}`} width="100%" height={height} role="img" aria-label={ariaLabel} style={{ display: 'block' }}>
      <line x1="10" y1={base} x2="410" y2={base} stroke={theme.palette.line.control} />
      {bars.map((b, i) => (
        <path key={b.key ?? i} d={barPath(10 + i * w + 1, w - 2, base - (b.value / max) * (base - 10), base)} fill={theme.palette.primary.main}>
          <title>{b.tip}</title>
        </path>
      ))}
      {range && (
        <>
          <text x="10" y={height - 5} fontSize="12" fill={text}>{range[0]}</text>
          <text x="410" y={height - 5} textAnchor="end" fontSize="12" fill={text}>{range[1]}</text>
        </>
      )}
    </svg>
  );
}

export default function DistributionBars({ bars, height = 190, labelled = false, range, ariaLabel, look }) {
  const theme = useTheme();
  if (look === 'design') return <DesignBars bars={bars} height={height} labelled={labelled} range={range} ariaLabel={ariaLabel} theme={theme} />;
  const max = Math.max(1, ...bars.map((b) => b.value));
  const left = labelled ? 8 : 4;
  const bottom = labelled ? 30 : 18;
  const top = labelled ? 16 : 6;
  const slot = (W - left * 2) / Math.max(bars.length, 1);
  const width = labelled ? Math.min(64, slot * 0.6) : Math.max(slot - 2, 1);
  const base = height - bottom;
  const text = theme.palette.text.secondary;
  return (
    <svg viewBox={`0 0 ${W} ${height}`} width="100%" height={height} role="img" aria-label={ariaLabel} style={{ display: 'block' }}>
      <line x1={left} x2={W - left} y1={base} y2={base} stroke={theme.palette.divider} />
      {bars.map((b, i) => {
        const h = ((base - top) * b.value) / max;
        const cx = left + slot * i + slot / 2;
        return (
          <g key={b.key ?? b.label ?? i}>
            <rect x={cx - width / 2} y={base - h} width={width} height={h} rx={labelled ? 4 : 1} fill={theme.palette.primary.main}>
              <title>{b.tip}</title>
            </rect>
            {labelled && (
              <>
                <text x={cx} y={base - h - 5} textAnchor="middle" fontSize="12" fill={theme.palette.text.primary}>{b.value.toLocaleString()}</text>
                <text x={cx} y={base + 16} textAnchor="middle" fontSize="12" fill={text}>{b.label}</text>
              </>
            )}
          </g>
        );
      })}
      {range && (
        <>
          <text x={left} y={height - 4} fontSize="12" fill={text}>{range[0]}</text>
          <text x={W - left} y={height - 4} textAnchor="end" fontSize="12" fill={text}>{range[1]}</text>
        </>
      )}
    </svg>
  );
}
