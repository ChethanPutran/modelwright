// XYChart: a small SVG chart of one or more series (numeric x: steps, epochs, rounds, log-scaled learning rates): thin lines and/or dots, light grid, optional reference lines (a memory
// limit) and vertical markers (epoch boundaries). Each point can carry a tooltip (<title>). 2+ series get a legend.
// Used by the run, sweep, checkpoint, federated and recipe screens; no chart library.
import { Box, Typography, useTheme } from '@mui/material';
import usePhone, { PHONE_CHART_WIDTH } from './usePhone';

const PAD = { left: 44, right: 14, top: 14, bottom: 22 };
// look="card": the designs' card chart (420 x 200): light grid, an axis line along the bottom, dots with a white ring.
const CARD_PAD = { left: 40, right: 10, top: 16, bottom: 24 };
const DEFAULT_COLORS = ['primary', 'warning', 'secondary', 'success', 'info'];

/** Up to `count` round tick values between lo and hi. */
function niceTicks(lo, hi, count = 4) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) return [lo];
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

const fmtDefault = (v) => {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '';
  const a = Math.abs(v);
  if (a !== 0 && (a < 0.001 || a >= 1e5)) return v.toExponential(0);
  return Number(v.toPrecision(3)).toString();
};

export default function XYChart({
  series, height = 200, xLog = false, yDomain, xDomain, yFormat = fmtDefault, xTicks, refLines = [], markers = [],
  ariaLabel, legend, width, look, yTicks, pad: padOverride, xLabelOffset, yLabelAt, gridColor: gridOverride,
}) {
  // xLabelOffset: x tick labels' baseline distance from the bottom edge (default 8 in the card look, else 6).
  // yLabelAt { x, dy, anchor }: y labels at x (left-aligned unless `anchor`), dy below their gridline.
  // gridColor: a palette path or colour for the gridlines. A marker may have its own `color`, `dash` and `notes`
  // ([{ text, y }]: short labels right of the marker, e.g. the latest values). A series' `endLabel` is a short text at
  // the end of its line ('#12 0.866').
  const card = look === 'card';
  const pad = { ...(card ? CARD_PAD : PAD), ...padOverride };
  const phone = usePhone();
  const fullWidth = width ?? (card ? 420 : 600);
  const W = phone ? Math.min(fullWidth, PHONE_CHART_WIDTH) : fullWidth;
  const theme = useTheme();
  const color = (c, i) => {
    const key = c || DEFAULT_COLORS[i % DEFAULT_COLORS.length];
    if (key.startsWith('#')) return key;
    const [group, shade = 'main'] = key.split('.');
    return theme.palette[group]?.[shade] || key;
  };
  const all = series.flatMap((s) => s.points).filter((p) => Number.isFinite(p.y) && Number.isFinite(p.x));
  const tx = (x) => (xLog ? Math.log10(x) : x);
  const xs = all.map((p) => tx(p.x)).concat(markers.map((m) => tx(m.x)));
  const ys = all.map((p) => p.y).concat(refLines.map((r) => r.y));
  const [x0, x1] = xDomain ? xDomain.map(tx) : [Math.min(...xs), Math.max(...xs)];
  let [y0, y1] = yDomain || [Math.min(...ys), Math.max(...ys)];
  if (!yDomain) {
    const pad = (y1 - y0) * 0.08 || Math.abs(y1) * 0.1 || 1;
    y0 -= pad;
    y1 += pad;
  }
  const H = height;
  const sx = (x) => pad.left + ((tx(x) - x0) / ((x1 - x0) || 1)) * (W - pad.left - pad.right);
  const sy = (y) => H - pad.bottom - ((y - y0) / ((y1 - y0) || 1)) * (H - pad.top - pad.bottom);
  const grid = (yTicks || niceTicks(y0, y1, 4)).filter((v) => v >= y0 && v <= y1);
  const gridColor = gridOverride
    ? (gridOverride.startsWith('#') ? gridOverride : gridOverride.split('.').reduce((o, k) => o?.[k], theme.palette))
    : card ? theme.palette.gridline : theme.palette.divider;
  const bottomTicks = xTicks || (all.length ? [Math.min(...all.map((p) => p.x)), Math.max(...all.map((p) => p.x))].map((v) => ({ value: v, label: fmtDefault(v) })) : []);
  const showLegend = legend ?? series.length > 1;
  const text = theme.palette.text.secondary;

  return (
    <Box>
      {showLegend && (
        <Box sx={{ display: 'flex', gap: 1.5, flexWrap: 'wrap', mb: 0.5 }}>
          {series.map((s, i) => (
            <Typography key={s.id} component="span" sx={{ fontSize: 12, display: 'inline-flex', alignItems: 'center', gap: 0.5 }}>
              <Box component="span" sx={{ width: 10, height: 3, borderRadius: 1, bgcolor: color(s.color, i) }} />
              {s.label}
            </Typography>
          ))}
        </Box>
      )}
      {all.length === 0 ? (
        <Typography
          variant="caption"
          component="div"
          sx={{
            color: "text.secondary",
            height,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center'
          }}>
          No data points yet.
        </Typography>
      ) : (
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" height={H} role="img" aria-label={ariaLabel} style={{ display: 'block' }}>
          {grid.map((g) => (
            <g key={g}>
              <line x1={pad.left} x2={W - pad.right} y1={sy(g)} y2={sy(g)} stroke={gridColor} strokeWidth="1" />
              <text x={yLabelAt ? yLabelAt.x : pad.left - 6} y={sy(g) + (yLabelAt?.dy ?? 3)} textAnchor={yLabelAt?.anchor || (yLabelAt ? 'start' : 'end')}
                    fontSize="12" fill={text}>{yFormat(g)}</text>
            </g>
          ))}
          {card && <line x1={pad.left} x2={W - pad.right} y1={H - pad.bottom} y2={H - pad.bottom} stroke={theme.palette.line.control} />}
          {bottomTicks.map((t, i) => (
            <text key={`${t.value}-${t.label}`} x={sx(t.value)} y={H - (xLabelOffset ?? (card ? 8 : 6))} fontSize="12" fill={text}
                  textAnchor={t.anchor || (i === 0 && bottomTicks.length > 1 ? 'start' : i === bottomTicks.length - 1 && i > 0 ? 'end' : 'middle')}>
              {t.label}
            </text>
          ))}
          {markers.map((m) => (
            <g key={`${m.x}-${m.label}`}>
              <line x1={sx(m.x)} x2={sx(m.x)} y1={pad.top} y2={H - pad.bottom} stroke={m.color ? color(m.color, 0) : theme.palette.divider}
                    strokeDasharray={m.dash || '2 3'} />
              <title>{m.label}</title>
              {(m.notes || []).map((n) => (
                <text key={n.text} x={sx(m.x) + 7} y={n.y} fontSize="12" fill={theme.palette.text.primary}>{n.text}</text>
              ))}
            </g>
          ))}
          {refLines.map((r) => (
            <g key={`${r.y}-${r.label}`}>
              <line x1={pad.left} x2={W - pad.right} y1={sy(r.y)} y2={sy(r.y)} stroke={color(r.color || 'error', 0)} strokeWidth="1.5" strokeDasharray="5 4" />
              {r.label && <text x={pad.left + 4} y={sy(r.y) - 5} fontSize="12" fill={theme.palette.text.primary}>{r.label}</text>}
            </g>
          ))}
          {series.map((s, i) => {
            const pts = s.points.filter((p) => Number.isFinite(p.y) && Number.isFinite(p.x));
            const c = color(s.color, i);
            return (
              <g key={s.id}>
                {s.line !== false && pts.length > 1 && (
                  <polyline points={pts.map((p) => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ')}
                            fill="none" stroke={c} strokeWidth="2" strokeLinejoin="round" />
                )}
                {s.endLabel && pts.length > 0 && (() => {
                  // A plain 10 px label at the line's end: right of it, or left of it and below when it would leave the plot.
                  const last = pts[pts.length - 1];
                  const right = sx(last.x) + 6 + s.endLabel.length * 5.5 <= W - pad.right;
                  return (
                    <text x={sx(last.x) + (right ? 6 : -6)} y={sy(last.y) + (right ? -2 : 12)} textAnchor={right ? 'start' : 'end'}
                          fontSize="12" fill={theme.palette.text.primary}>{s.endLabel}</text>
                  );
                })()}
                {s.labelLast && pts.length > 0 && (() => {
                  const last = pts[pts.length - 1];
                  return (
                    <g>
                      <circle cx={sx(last.x)} cy={sy(last.y)} r={4} fill={c} stroke={theme.palette.background.paper} strokeWidth={2} />
                      <text x={sx(last.x) + 8} y={sy(last.y) + 4} fontSize="12" fill={theme.palette.text.primary}>{(s.labelFormat || yFormat)(last.y)}</text>
                    </g>
                  );
                })()}
                {pts.map((p) => (
                  <circle key={`${p.x}-${p.y}-${p.tip || ''}`} cx={sx(p.x)} cy={sy(p.y)}
                          r={p.r ?? (s.dots ? 3.5 : 6)}
                          fill={p.fill ? color(p.fill, i) : s.dots ? c : 'transparent'}
                          stroke={p.stroke ? color(p.stroke, i) : s.dots ? theme.palette.background.paper : 'none'}
                          strokeWidth={p.strokeWidth ?? (s.dots ? (card ? 2 : 1.5) : 0)}>
                    {p.tip && <title>{p.tip}</title>}
                  </circle>
                ))}
                {pts.filter((p) => p.label).map((p) => (
                  <text key={`label-${p.x}`} x={sx(p.x)} y={sy(p.y) - 12} textAnchor="middle" fontSize="12" fontWeight="600" fill={theme.palette.text.primary}>{p.label}</text>
                ))}
              </g>
            );
          })}
        </svg>
      )}
    </Box>
  );
}
