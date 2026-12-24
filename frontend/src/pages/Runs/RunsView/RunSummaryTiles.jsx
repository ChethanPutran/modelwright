// The figures of a run that does not train (data pipelines, evaluations, optimizations, deployments, batch
// inference): how far its steps got, how long they took and, when the run has one, its headline metric. A run that
// trains shows loss, accuracy and the learning rate instead (RunChart).
import { Box } from '@mui/material';
import { StatTile, designTileSx } from '../../../components/ui';
import { keyLabel } from '../../../utils/metricFormat';
import { minutesSeconds, runSeconds } from './runText';

const DONE = new Set(['completed', 'succeeded']);
const tile = { ...designTileSx, flex: '1 1 120px' };

export default function RunSummaryTiles({ run, now }) {
  const steps = run.steps || [];
  const done = steps.filter((s) => DONE.has(s.status)).length;
  const seconds = runSeconds(run, now);
  const m = run.headline_metric;
  return (
    <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: '10px' }}>
      <StatTile sx={tile} label="Steps done" value={`${done} / ${steps.length}`}
                hint={steps.some((s) => s.status === 'failed') ? 'a step failed' : ' '} hintColor="error.main" />
      <StatTile sx={tile} label="Step time" value={seconds === null ? '—' : minutesSeconds(seconds)} hint="minutes:seconds" />
      {m && <StatTile sx={tile} label={m.label || keyLabel(m.name)} value={Number(m.value).toFixed(3)} hint=" " />}
    </Box>
  );
}
