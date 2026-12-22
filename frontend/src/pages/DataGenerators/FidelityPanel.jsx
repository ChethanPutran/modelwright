// The fidelity verifier's metrics in a run's report (D25 §8.12): how close the generated rows are to a real dataset.
import { Box, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { StatTile } from '../../components/ui';
import { percentText } from './generatorDocument';

const distanceText = (c) => c.distance.toFixed(3);
const pText = (c) => (typeof c.p_value === 'number' ? c.p_value.toFixed(3) : '—');

export default function FidelityPanel({ metrics }) {
  if (!metrics) return null;
  const { score, columns = [], skipped = {}, correlation, closest, copies = 0 } = metrics;
  const skippedNames = Object.keys(skipped);
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }} aria-label="Fidelity">
      <Typography sx={{ fontSize: 13, fontWeight: 600 }}>Fidelity to the real dataset</Typography>
      <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', gap: 1 }}>
        <StatTile dense label="Closeness" value={percentText(score) || '—'} />
        <StatTile dense label="Correlation drift" value={correlation ? correlation.mean_abs_diff.toFixed(3) : '—'} />
        <StatTile dense label="Closer than real" value={closest ? percentText(closest.closer_share) : '—'} />
        <StatTile dense label="Copies of real rows" value={copies.toLocaleString()} />
      </Box>
      {columns.length > 0 && (
        <Table size="small" aria-label="Columns by distance">
          <TableHead>
            <TableRow><TableCell>Column</TableCell><TableCell>Kind</TableCell><TableCell align="right">Distance</TableCell><TableCell align="right">p-value</TableCell></TableRow>
          </TableHead>
          <TableBody>
            {columns.map((c) => (
              <TableRow key={c.column}>
                <TableCell>{c.column}</TableCell><TableCell>{c.type}</TableCell>
                <TableCell align="right">{distanceText(c)}</TableCell><TableCell align="right">{pText(c)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>
        {[
          'Distance: 0 is identical, 1 is disjoint (worst columns first).',
          closest && `Median distance to the closest real row: ${closest.synthetic_median} (real rows held out: ${closest.real_median}).`,
          correlation && `Largest correlation change: ${correlation.worst_pair.join(' and ')} (${correlation.worst_real} real, ${correlation.worst_synthetic} generated).`,
          skippedNames.length > 0 && `Not compared: ${skippedNames.map((n) => `${n} (${skipped[n]})`).join(', ')}.`,
        ].filter(Boolean).join(' ')}
      </Typography>
    </Box>
  );
}
