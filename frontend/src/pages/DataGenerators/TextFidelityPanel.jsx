// The text fidelity verifier's metrics in a run's report (D25 §8.15): how close the generated texts are to real ones.
import { Box, Typography } from '@mui/material';
import { StatTile } from '../../components/ui';
import { textFidelityNotes } from './generatorDocument';

export default function TextFidelityPanel({ metrics }) {
  if (!metrics) return null;
  const { generated, real_held_out: held, copies = 0 } = metrics;
  const pct = (v) => (typeof v === 'number' ? `${Math.round(v * 100)}%` : '—');
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }} aria-label="Text fidelity">
      <Typography sx={{ fontSize: 13, fontWeight: 600 }}>Fidelity to the real texts</Typography>
      {metrics.note && <Typography sx={{ fontSize: 12 }}>{metrics.note}</Typography>}
      {generated && (
        <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', gap: 1 }}>
          <StatTile dense label="Median similarity to nearest real" value={generated.median.toFixed(2)} />
          <StatTile dense label="Near copies" value={pct(generated.near_copies)} />
          <StatTile dense label="Words seen in real texts" value={pct(metrics.vocabulary_in_real)} />
          <StatTile dense label="Copies of real texts" value={copies.toLocaleString()} />
        </Box>
      )}
      <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>{textFidelityNotes(metrics, held).join(' ')}</Typography>
    </Box>
  );
}
