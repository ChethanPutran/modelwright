// Metrics by slice (evaluation report, model card): samples, each metric, the difference to the whole test set
// and, when a target is set, whether the slice meets it. Metric labels come from `labels` (key -> label).
// `statusAs="delta"` shows the target status as the colour of the difference (below target: error) instead of a
// column; `statusAs="text"` keeps the column but writes it as the designs' coloured "● Meets target" text;
// `sliceLabel` and `samplesLabel` name the first two columns (e.g. "Condition", "Images").
import { Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import StatusDot from './StatusDot';
import { stateTone } from './stateTone';
import { statusLabel } from './status';
import { deltaColor, formatDelta, formatMetric, keyLabel } from '../../utils/metricFormat';

const statusDeltaColor = (slice, delta) => {
  if (slice.status === 'below_target') return 'error.main';
  return typeof delta === 'number' && delta > 0 ? 'success.main' : 'text.secondary';
};

export default function SliceTable({
  slices = [], labels = {}, metrics, showDelta = true, statusAs = 'column', sliceLabel = 'Slice', samplesLabel = 'Samples', sx,
}) {
  if (!slices.length) {
    return (
      <Typography variant="body2" sx={{
        color: "text.secondary"
      }}>No slices: the dataset has no metadata to slice by.</Typography>
    );
  }
  const keys = metrics || Object.keys(slices[0].metrics || {});
  const deltaKey = keys[0];
  const hasStatus = (statusAs === 'column' || statusAs === 'text') && slices.some((s) => s.status);
  return (
    <Table size="small" aria-label={`Metrics by ${sliceLabel.toLowerCase()}`} sx={sx}>
      <TableHead>
        <TableRow>
          <TableCell>{sliceLabel}</TableCell>
          <TableCell align="right">{samplesLabel}</TableCell>
          {keys.map((k) => <TableCell key={k} align="right">{labels[k] || keyLabel(k)}</TableCell>)}
          {showDelta && <TableCell align="right">vs overall</TableCell>}
          {hasStatus && <TableCell>Status</TableCell>}
        </TableRow>
      </TableHead>
      <TableBody>
        {slices.map((s) => {
          const delta = s.delta_vs_overall?.[deltaKey];
          return (
            <TableRow key={s.name}>
              <TableCell>{s.name}</TableCell>
              <TableCell align="right">{s.samples.toLocaleString()}</TableCell>
              {keys.map((k) => <TableCell key={k} align="right">{formatMetric(s.metrics?.[k])}</TableCell>)}
              {showDelta && <TableCell align="right" sx={{ color: statusAs === 'delta' ? statusDeltaColor(s, delta) : deltaColor(delta) }}>{formatDelta(delta)}</TableCell>}
              {hasStatus && (
                statusAs === 'text'
                  ? (
                    <TableCell sx={{ color: s.status === 'below_target' ? 'warning.main' : 'success.main' }}>
                      {s.status && `${s.status === 'below_target' ? '▲' : '●'} ${statusLabel(s.status)}`}
                    </TableCell>
                  )
                  : <TableCell>{s.status && <StatusDot tone={stateTone(s.status)} label={statusLabel(s.status)} size="small" />}</TableCell>
              )}
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}
