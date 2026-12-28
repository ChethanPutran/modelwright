// What a run's plugin steps returned to be shown (GET /pipelines/executions/{id}/views, D27 §6). Plugins ship no
// JavaScript: each view names one of the core's viewers below and holds its data. Shows nothing for a run without
// any. A new viewer is added here and in backend/src/backend/core/pipeline/engine/viewers.py.
import { useRef, useState } from 'react';
import { Box, Slider, Table, TableBody, TableCell, TableHead, TableRow, Typography, useTheme } from '@mui/material';
import ApiImage from '../../../components/ui/ApiImage';
import { ApiAudio, ApiVideo } from '../../../components/ui/ApiMedia';
import Panel from '../../../components/ui/Panel';
import XYChart from '../../../components/ui/XYChart';
import { COMPACT_TABLE_SX } from '../../../components/ui/tableStyles';
import { seriesColor } from '../../../components/ui/seriesColor';
import {
  actionText, chartSeries, episodeReturns, isVideo, labelIndex, normalizePoints, projectPoints,
} from './runViews';

const MEDIA_SX = { width: '100%', borderRadius: '6px', display: 'block' };
const GRID_SX = { display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(120px, 1fr))', gap: 1 };
const Caption = ({ children }) => children ? <Typography sx={{ fontSize: 11, color: 'text.secondary', mt: 0.5 }}>{children}</Typography> : null;

function Files({ view, render }) {
  return (
    <Box sx={GRID_SX}>
      {view.files.map((file, i) => (
        <Box key={file}>
          {render(view.file_urls?.[i], view.captions?.[i] || file)}
          <Caption>{view.captions?.[i]}</Caption>
        </Box>
      ))}
    </Box>
  );
}

const ImageGrid = ({ view }) => <Files view={view} render={(src, alt) => <ApiImage src={src} alt={alt} sx={MEDIA_SX} />} />;

const Clips = ({ view }) => (
  <Files view={view} render={(src, alt) => (isVideo(src) ? <ApiVideo src={src} label={alt} sx={MEDIA_SX} /> : <ApiImage src={src} alt={alt} sx={MEDIA_SX} />)} />
);

const Sounds = ({ view }) => (
  <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
    {view.files.map((file, i) => (
      <Box key={file}>
        <Caption>{view.captions?.[i] || file}</Caption>
        <ApiAudio src={view.file_urls?.[i]} label={view.captions?.[i] || file} />
      </Box>
    ))}
  </Box>
);

function Chart({ view }) {
  return (
    <Box>
      <XYChart series={chartSeries(view)} height={200} look="card" ariaLabel={view.title} />
      {(view.x_label || view.y_label) && (
        <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>
          {[view.y_label, view.x_label].filter(Boolean).join(' by ')}
        </Typography>
      )}
    </Box>
  );
}

const cell = (v) => (v === null || v === undefined ? '—' : typeof v === 'number' && !Number.isInteger(v) ? v.toFixed(4) : String(v));

const DataTable = ({ view }) => (
  <Box sx={{ maxHeight: 360, overflow: 'auto' }}>
    <Table size="small" stickyHeader sx={COMPACT_TABLE_SX} aria-label={view.title}>
      <TableHead><TableRow>{view.columns.map((c) => <TableCell key={c}>{c}</TableCell>)}</TableRow></TableHead>
      <TableBody>
        {view.rows.map((row, r) => (
          <TableRow key={r}>{row.map((v, c) => <TableCell key={view.columns[c]}>{cell(v)}</TableCell>)}</TableRow>
        ))}
      </TableBody>
    </Table>
  </Box>
);

const SIZE = 320;

function Points({ view }) {
  const theme = useTheme();
  const [angle, setAngle] = useState({ yaw: 0.6, pitch: 0.4 });
  const drag = useRef(null);
  const unit = normalizePoints(view.points);
  const shown = projectPoints(unit, angle.yaw, angle.pitch)
    .map((p, i) => ({ p, label: view.labels?.[i] }))
    .sort((a, b) => a.p[2] - b.p[2]); // far points first, so near ones are drawn over them
  const colours = labelIndex(view.labels);
  const r = Math.max(1, Math.min(3, 600 / Math.sqrt(view.points.length + 1)));
  const half = SIZE / 2 - 8;
  const move = (e) => {
    if (!drag.current) return;
    const [x, y] = drag.current;
    drag.current = [e.clientX, e.clientY];
    setAngle((a) => ({ yaw: a.yaw + (e.clientX - x) / 100, pitch: Math.max(-1.5, Math.min(1.5, a.pitch + (e.clientY - y) / 100)) }));
  };
  return (
    <Box>
      <Box component="svg" viewBox={`0 0 ${SIZE} ${SIZE}`} role="img" aria-label={`${view.title}: ${view.points.length} points; drag to turn`}
           sx={{ width: '100%', maxWidth: SIZE, display: 'block', mx: 'auto', cursor: 'grab', touchAction: 'none', bgcolor: 'background.default', borderRadius: '6px' }}
           onPointerDown={(e) => { drag.current = [e.clientX, e.clientY]; e.currentTarget.setPointerCapture?.(e.pointerId); }}
           onPointerMove={move} onPointerUp={() => { drag.current = null; }} onPointerLeave={() => { drag.current = null; }}>
        {shown.map(({ p, label }, i) => (
          <circle key={i} cx={SIZE / 2 + p[0] * half * 0.8} cy={SIZE / 2 - p[1] * half * 0.8} r={r}
                  fill={seriesColor(theme, label === undefined ? 0 : colours.get(label))} fillOpacity={0.45 + 0.4 * ((p[2] + 1.8) / 3.6)} />
        ))}
      </Box>
      {colours.size > 1 && (
        <Box sx={{ display: 'flex', gap: 1.5, flexWrap: 'wrap', justifyContent: 'center', mt: 0.5 }}>
          {[...colours].map(([label, i]) => (
            <Typography key={label} component="span" sx={{ fontSize: 11, display: 'inline-flex', alignItems: 'center', gap: 0.5 }}>
              <Box component="span" sx={{ width: 8, height: 8, borderRadius: '50%', bgcolor: seriesColor(theme, i) }} />{label}
            </Typography>
          ))}
        </Box>
      )}
    </Box>
  );
}

function Episode({ view }) {
  const [at, setAt] = useState(0);
  const steps = view.steps;
  const step = steps[Math.min(at, steps.length - 1)];
  const returns = episodeReturns(steps);
  // The newest frame at or before this step: an environment may draw only some steps.
  const frame = steps.slice(0, at + 1).reverse().find((s) => s.frame_url)?.frame_url;
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
      {frame && <ApiImage src={frame} alt={`Step ${at + 1}`} sx={{ ...MEDIA_SX, maxWidth: 420, mx: 'auto' }} />}
      <Slider size="small" min={0} max={steps.length - 1} value={at} onChange={(_, v) => setAt(v)}
              aria-label="Episode step" disabled={steps.length < 2} />
      <Typography sx={{ fontSize: 12 }}>
        Step {at + 1} of {steps.length} · action {actionText(step.action)} · reward {Number(step.reward).toFixed(3)} · return so far {returns[at].toFixed(3)}
      </Typography>
      {steps.length > 1 && (
        <XYChart series={[{ id: 'return', label: 'Return', points: returns.map((y, i) => ({ x: i + 1, y })) }]} height={120}
                 look="card" ariaLabel={`${view.title}: return by step`} markers={[{ x: at + 1 }]} />
      )}
    </Box>
  );
}

const VIEWER_COMPONENTS = {
  image_grid: ImageGrid, clips: Clips, sounds: Sounds, chart: Chart, table: DataTable, points: Points, episode: Episode,
};

export default function RunViews({ data }) {
  const steps = data?.steps || [];
  if (!steps.length) return null;
  const several = steps.length > 1;
  return steps.flatMap((step) => step.views.map((view, i) => {
    const Viewer = VIEWER_COMPONENTS[view.viewer];
    const title = several ? `${step.step_name} · ${view.title}` : view.title;
    return (
      <Panel key={`${step.node_id}-${i}`} variant="card" title={title}>
        {Viewer ? <Viewer view={view} />
          : <Typography variant="body2" color="text.secondary">This platform has no {data.viewers?.[view.viewer] || view.viewer} viewer.</Typography>}
      </Panel>
    );
  }));
}
