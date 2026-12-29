// The run's metric chart by epoch or step (the design's 700 x 210 card chart): loss (train and validation), the run's
// score (accuracy, R² or perplexity) or the learning rate, with a dashed line at the latest epoch and its values beside it.
import { useState } from 'react';
import { Box } from '@mui/material';
import { Panel, SegmentedControl, cardHeadSx } from '../../../components/ui';
import XYChart from '../../../components/ui/XYChart';
import { valueAxis, xAxis } from './runChartAxis.js';
import { runScore } from './runScore';

const viewsOf = (score) => [
  { id: 'loss', label: 'Loss', title: 'Loss', lines: [['train_loss', 'Train', 'train', 'primary.main'], ['val_loss', 'Validation', 'val', 'orange.main']] },
  ...(score ? [{ id: 'score', label: score.short, title: score.label, lines: [[score.key, 'Validation', 'val', 'orange.main']] }] : []),
  { id: 'lr', label: 'Learning rate', title: 'Learning rate', lines: [['learning_rate', 'Learning rate', 'lr', 'primary.main']] },
];
// The design's geometry: epoch e at x = 25 + 15 e, the scale from y 170 (0) to y 20 (top), y labels ending at x 25.
const W = 700;
const H = 210;
const PAD = { left: 40, right: 10, top: 20, bottom: 40 };

export default function RunChart({ series, epochs, epoch = null }) {
  const [view, setView] = useState('loss');
  const views = viewsOf(runScore(series));
  const v = views.find((x) => x.id === view) || views[0];
  const lines = v.lines.filter(([key]) => series[key]?.length);
  const values = lines.flatMap(([key]) => series[key].map((p) => p[1]));
  const { domain, ticks: yTicks, format } = valueAxis(values);
  const lastEpoch = Math.max(0, ...lines.flatMap(([key]) => series[key].map((p) => p[0])));
  const { xMax, ticks, unit } = xAxis(lastEpoch, epochs, (W - PAD.left - PAD.right) / 15, epoch);
  return (
    <Panel
      variant="card"
      headerSx={{ gap: '16px', fontSize: 12, ...cardHeadSx }}
      sx={{ gap: '8px' }}
      title={(
        <Box component="span" sx={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
          <Box component="span" sx={{ fontSize: 13, fontWeight: 600 }}>{v.title}</Box>
          {lines.length > 1 && lines.map(([key, label, , color]) => (
            <Box key={key} component="span" sx={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: 12, fontWeight: 400 }}>
              <Box component="span" sx={{ width: 14, height: 2, bgcolor: color }} />{label}
            </Box>
          ))}
        </Box>
      )}
      actions={<SegmentedControl variant="pill" ariaLabel="Metric" value={v.id} onChange={setView} options={views} small />}
    >
      <XYChart
        ariaLabel={`${v.title} by ${unit}`}
        width={W}
        height={H}
        pad={PAD}
        xDomain={[0, xMax]}
        yDomain={domain}
        yTicks={yTicks}
        yFormat={format}
        yLabelAt={{ x: 25, dy: 4, anchor: 'end' }}
        gridColor="gridline"
        xLabelOffset={16}
        xTicks={[...ticks, { value: (xMax * (640 - PAD.left)) / (W - PAD.left - PAD.right), label: unit, anchor: 'start' }]}
        legend={false}
        markers={lastEpoch ? [{
          x: lastEpoch, label: `${unit} ${lastEpoch}`, color: 'line.frame', dash: '3 3',
          // The latest values beside the marker, the higher one first (as the design writes val above train).
          notes: lines.map(([key, , short]) => ({ short, value: series[key][series[key].length - 1][1] }))
            .sort((a, b) => b.value - a.value)
            .map((n, i) => ({ text: `${n.short} ${n.value.toFixed(3)}`, y: 112 + 28 * i })),
        }] : []}
        series={lines.map(([key, label, , color]) => ({
          id: key, label, color, points: series[key].map(([x, y]) => ({ x, y })),
        }))}
      />
    </Panel>
  );
}
