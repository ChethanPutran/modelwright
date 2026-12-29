// A simple time-series chart in SVG: thin lines, a legend for two or more series, gridlines, and a <title> tooltip
// on each line. `series` = [{ key, label, points: [{ t, value }], color? (theme path) }]; values share one y scale
// from 0 to `yMax`.
import { Box, Typography, useTheme } from '@mui/material';
import usePhone, { PHONE_CHART_WIDTH } from './usePhone';
import { seriesColor } from './seriesColor';

const TOP = 10;


const timeLabel = (ms, spanMs) => {
  const d = new Date(ms);
  return spanMs > 2 * 86400000
    ? d.toLocaleDateString(undefined, { weekday: 'short' })
    : d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
};

// Optional design styling (defaults keep the original look): `legend` false hides the built-in legend, `palette`
// 'design' picks the designs' series colours, `xTicks` = [{ t, label }] replaces the evenly spaced time labels, and
// `look` 'design' draws solid light gridlines, 10 px labels, 2 px lines and a 170 px high chart. For other design
// charts: `width`/`height` (the viewBox, drawn at that height in the design look), `left` (the y axis), `top` (the
// y of `yMax`) and `gridValues` (the gridlines, default half and full scale).
export default function LineChart({
  series, yMax = 100, unit = '%', ariaLabel, ticks = 5, legend = true, palette = 'default', xTicks: givenTicks, look = 'default',
  width = 420, height: H = 170, left: LEFT = 34, top: givenTop, gridValues,
}) {
  const theme = useTheme();
  const phone = usePhone();
  const W = phone ? Math.min(width, PHONE_CHART_WIDTH) : width;
  const times = series.flatMap((s) => s.points.map((p) => new Date(p.t).getTime())).filter((t) => !Number.isNaN(t));
  if (!times.length) {
    return (
      <Typography variant="body2" sx={{
        color: "text.secondary"
      }}>No samples yet.</Typography>
    );
  }
  const t0 = Math.min(...times);
  const t1 = Math.max(...times);
  const span = Math.max(t1 - t0, 1);
  const RIGHT = W - 10;
  const BOTTOM = H - 24;
  // A single moment (one measurement so far) sits at the right end, where the latest values are.
  const x = (t) => (t1 === t0 ? RIGHT : LEFT + ((t - t0) / span) * (RIGHT - LEFT));
  // The design look puts the top of the scale at y = 16 (146 - 100 × 1.3).
  const top = givenTop ?? (look === 'design' ? 16 : TOP);
  const y = (v) => BOTTOM - (Math.max(0, Math.min(v, yMax)) / yMax) * (BOTTOM - top);
  const grid = gridValues || [yMax / 2, yMax];
  const xTicks = givenTicks
    || Array.from({ length: ticks }, (_, i) => ({ t: t0 + (span * i) / (ticks - 1), label: timeLabel(t0 + (span * i) / (ticks - 1), span) }));
  const muted = theme.palette.text.secondary;
  const design = look === 'design';
  const font = design ? 10 : 7.5;
  const paletteColor = (path) => String(path).split('.').reduce((o, k) => o?.[k], theme.palette) || path;
  const color = (i) => (series[i]?.color ? paletteColor(series[i].color) : seriesColor(theme, i, palette));

  return (
    <Box>
      {legend && series.length > 1 && (
        <Box sx={{ display: 'flex', gap: 1.5, flexWrap: 'wrap', justifyContent: 'flex-end', mb: 0.5 }}>
          {series.map((s, i) => (
            <Box key={s.key} component="span" sx={{ display: 'inline-flex', alignItems: 'center', gap: 0.5, fontSize: 12 }}>
              <Box component="span" sx={{ width: 7, height: 7, borderRadius: '50%', bgcolor: color(i) }} />
              {s.label}
            </Box>
          ))}
        </Box>
      )}
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: design ? H : 'auto', display: 'block' }} role="img" aria-label={ariaLabel}>
        <line x1={LEFT} y1={BOTTOM} x2={RIGHT} y2={BOTTOM} stroke={design ? theme.palette.control : theme.palette.divider} />
        {grid.map((g) => (
          <g key={g}>
            <line x1={LEFT} y1={y(g)} x2={RIGHT} y2={y(g)} stroke={design ? theme.palette.gridline : theme.palette.divider} strokeDasharray={design ? undefined : '2 3'} />
            <text x={LEFT - 6} y={y(g) + 3} textAnchor="end" fontSize={font} fill={muted}>{`${g}${unit}`}</text>
          </g>
        ))}
        {series.map((s, i) => (s.points.length === 1 ? (
          // One point draws no line: a dot, so a chart with a single measurement is not empty.
          <circle key={s.key} cx={x(new Date(s.points[0].t).getTime())} cy={y(s.points[0].value)} r={design ? 3 : 2.5} fill={color(i)}>
            <title>{s.label}</title>
          </circle>
        ) : (
          <polyline
            key={s.key}
            fill="none"
            stroke={color(i)}
            strokeWidth={design ? 2 : 1.5}
            strokeLinejoin="round"
            points={s.points.map((p) => `${x(new Date(p.t).getTime()).toFixed(1)},${y(p.value).toFixed(1)}`).join(' ')}
          >
            <title>{s.label}</title>
          </polyline>
        )))}
        {xTicks.map((tick, i) => (
          <text
            key={tick.t} x={x(new Date(tick.t).getTime())} y={design ? H - 8 : H - 8} fontSize={font} fill={muted}
            textAnchor={design ? 'middle' : i === 0 ? 'start' : i === xTicks.length - 1 ? 'end' : 'middle'}
          >
            {tick.label}
          </text>
        ))}
      </svg>
    </Box>
  );
}
