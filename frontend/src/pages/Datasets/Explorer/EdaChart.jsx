// One suggested EDA chart (a spec of GET /datasets/{id}/eda): bar, box, scatter or line, drawn with recharts (the box
// plot is a plain SVG: recharts has no box series). The screen knows only these four shapes, not the modalities.
import { Box, Typography } from '@mui/material';
import { useTheme } from '@mui/material/styles';
import {
  Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from 'recharts';
import { Panel, cardHeadSx } from '../../../components/ui';

const HEIGHT = 220;
const BOX_ROW = 26;
const BOX_LABEL = 120;
const AXIS = { fontSize: 11 };
const fmt = (v) => (typeof v === 'number' ? Number(v.toPrecision(4)).toLocaleString() : String(v));

function BoxPlot({ data }) {
  const theme = useTheme();
  const width = 520;
  const plot = width - BOX_LABEL - 90;
  return (
    <Box component="svg" viewBox={`0 0 ${width} ${data.length * BOX_ROW + 6}`} role="img" aria-label="Box plots" sx={{ width: '100%', maxHeight: 320 }}>
      {data.map((d, i) => {
        const span = d.max - d.min || 1;
        const x = (v) => BOX_LABEL + ((v - d.min) / span) * plot;
        const y = i * BOX_ROW + BOX_ROW / 2 + 3;
        return (
          <g key={d.label}>
            <title>{`${d.label}: min ${fmt(d.min)}, Q1 ${fmt(d.q1)}, median ${fmt(d.median)}, Q3 ${fmt(d.q3)}, max ${fmt(d.max)}, ${d.outliers} outlier(s)`}</title>
            <text x={BOX_LABEL - 8} y={y + 4} textAnchor="end" fontSize="11" fill={theme.palette.text.primary}>{String(d.label).slice(0, 18)}</text>
            <line x1={x(d.min)} x2={x(d.max)} y1={y} y2={y} stroke={theme.palette.text.secondary} />
            <rect x={x(d.q1)} y={y - 8} width={Math.max(2, x(d.q3) - x(d.q1))} height={16} fill={theme.palette.primary.light} stroke={theme.palette.primary.main} />
            <line x1={x(d.median)} x2={x(d.median)} y1={y - 8} y2={y + 8} stroke={theme.palette.primary.dark} strokeWidth="2" />
            <text x={BOX_LABEL + plot + 8} y={y + 4} fontSize="10" fill={theme.palette.text.secondary}>{d.outliers ? `${d.outliers} outliers` : ''}</text>
          </g>
        );
      })}
    </Box>
  );
}

function Plot({ spec }) {
  const theme = useTheme();
  const color = theme.palette.primary.main;
  const lines = [color, theme.palette.warning.main, theme.palette.success.main];
  const axes = (
    <>
      <CartesianGrid strokeDasharray="3 3" stroke={theme.palette.divider} />
      <Tooltip />
    </>
  );
  if (spec.type === 'box') return <BoxPlot data={spec.data} />;
  if (spec.type === 'scatter') {
    return (
      <ResponsiveContainer width="100%" height={HEIGHT}>
        <ScatterChart margin={{ left: 4, right: 12, top: 8, bottom: 16 }}>
          {axes}
          <XAxis type="number" dataKey="x" name={spec.x_label || 'x'} tick={AXIS} label={{ value: spec.x_label, position: 'insideBottom', offset: -8, fontSize: 11 }} />
          <YAxis type="number" dataKey="y" name={spec.y_label || 'y'} tick={AXIS} />
          <Scatter data={spec.data} fill={color} fillOpacity={0.6} />
        </ScatterChart>
      </ResponsiveContainer>
    );
  }
  if (spec.type === 'line') {
    return (
      <ResponsiveContainer width="100%" height={HEIGHT}>
        <LineChart margin={{ left: 4, right: 12, top: 8, bottom: 8 }}>
          {axes}
          <XAxis dataKey="x" type="category" allowDuplicatedCategory={false} tick={AXIS} tickFormatter={(v) => String(v).slice(0, 10)} minTickGap={40} />
          <YAxis tick={AXIS} />
          <Legend />
          {spec.data.map((s, i) => <Line key={s.name} data={s.points} dataKey="y" name={s.name} stroke={lines[i % lines.length]} dot={false} strokeWidth={1.5} isAnimationActive={false} />)}
        </LineChart>
      </ResponsiveContainer>
    );
  }
  return (
    <ResponsiveContainer width="100%" height={HEIGHT}>
      <BarChart data={spec.data} margin={{ left: 4, right: 12, top: 8, bottom: 8 }}>
        {axes}
        <XAxis dataKey="label" tick={AXIS} interval={0} angle={spec.data.length > 8 ? -35 : 0} textAnchor={spec.data.length > 8 ? 'end' : 'middle'} height={spec.data.length > 8 ? 60 : 30} tickFormatter={(v) => String(v).slice(0, 14)} />
        <YAxis tick={AXIS} label={spec.y_label ? { value: spec.y_label, angle: -90, position: 'insideLeft', fontSize: 11 } : undefined} />
        <Bar dataKey="value" name={spec.y_label || 'count'} fill={color} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export default function EdaChart({ spec }) {
  return (
    <Panel variant="card" headerSx={cardHeadSx} title={spec.title} sx={{ gap: '8px' }}>
      {spec.data.length ? <Plot spec={spec} /> : <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>Nothing to draw.</Typography>}
      <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>{spec.why}</Typography>
    </Panel>
  );
}
