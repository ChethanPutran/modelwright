// A small histogram in SVG: bars from `counts` over `binEdges` (n+1 edges for n bins), an axis with the first, zero
// (when in range) and last edge, and a <title> tooltip per bar. Width follows the container. `width` and `axisRoom`
// (optional) set the drawing's width and the room under the bars for the axis labels; `typographicMinus` prints −6.
import { Box } from '@mui/material';
import { useTheme } from '@mui/material/styles';

const H = 100;

const plain = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Number(v.toPrecision(3)).toString());

export default function Histogram({ binEdges = [], counts = [], height = 120, label, width: W = 280, axisRoom = 16, typographicMinus = false }) {
  const theme = useTheme();
  const fmt = (v) => (typographicMinus ? plain(v).replace('-', '−') : plain(v));
  const max = Math.max(1, ...counts);
  const total = counts.reduce((a, b) => a + b, 0) || 1;
  const lo = binEdges[0];
  const hi = binEdges[binEdges.length - 1];
  const bw = W / Math.max(1, counts.length);
  const zero = lo < 0 && hi > 0 ? ((0 - lo) / (hi - lo)) * W : null;
  return (
    <Box component="svg" viewBox={`0 0 ${W} ${H + axisRoom}`} role="img" aria-label={label} sx={{ width: '100%', height }}>
      <Box component="line" x1={0} y1={H} x2={W} y2={H} sx={{ stroke: (t) => t.palette.divider }} />
      {counts.map((c, i) => {
        const h = Math.max(c ? 1 : 0, (c / max) * (H - 8));
        return (
          // A plain <rect>: MUI's Box takes width/height as CSS system props, not SVG attributes (ISS-0066).
          <rect key={i} x={i * bw + 1} y={H - h} width={Math.max(1, bw - 2)} height={h} rx={2} fill={theme.palette.primary.main}>
            <title>{`${fmt(binEdges[i])} to ${fmt(binEdges[i + 1])}: ${c.toLocaleString()} (${((c / total) * 100).toFixed(1)}%)`}</title>
          </rect>
        );
      })}
      {lo !== undefined && (
        <Box component="g" sx={{ fill: (t) => t.palette.text.secondary, fontSize: 11 }}>
          <text x={0} y={H + 14}>{fmt(lo)}</text>
          {zero !== null && <text x={zero} y={H + 14} textAnchor="middle">0</text>}
          <text x={W} y={H + 14} textAnchor="end">{fmt(hi)}</text>
        </Box>
      )}
    </Box>
  );
}
