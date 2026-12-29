// An episode to step through: the picture of each step with its action and reward, and the return so far. Used by the
// Runs screen (a plugin's `episode` view) and the Dataset Explorer. `steps`: [{ action, reward, frame_url, observation }].
import { useState } from 'react';
import { Box, Slider, Typography } from '@mui/material';
import { actionText, episodeReturns } from '../../utils/episodes';
import ApiImage from './ApiImage';
import XYChart from './XYChart';

export default function EpisodeReplay({ steps, title, frameWidth = 420 }) {
  const [at, setAt] = useState(0);
  const step = steps[Math.min(at, steps.length - 1)];
  const returns = episodeReturns(steps);
  // The newest frame at or before this step: an environment may draw only some steps.
  const frame = steps.slice(0, at + 1).reverse().find((s) => s.frame_url)?.frame_url;
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
      {frame && <ApiImage src={frame} alt={`Step ${at + 1}`} sx={{ width: '100%', borderRadius: '6px', display: 'block', maxWidth: frameWidth, mx: 'auto' }} />}
      <Slider size="small" min={0} max={steps.length - 1} value={at} onChange={(_, v) => setAt(v)}
              aria-label="Episode step" disabled={steps.length < 2} />
      <Typography sx={{ fontSize: 12 }}>
        Step {at + 1} of {steps.length} · action {actionText(step.action)} · reward {Number(step.reward).toFixed(3)} · return so far {returns[at].toFixed(3)}
      </Typography>
      {step.observation?.length > 0 && (
        <Typography sx={{ fontSize: 11, color: 'text.secondary', overflowWrap: 'anywhere' }}>Observation {actionText(step.observation)}</Typography>
      )}
      {steps.length > 1 && (
        <XYChart series={[{ id: 'return', label: 'Return', points: returns.map((y, i) => ({ x: i + 1, y })) }]} height={120}
                 look="card" ariaLabel={`${title}: return by step`} markers={[{ x: at + 1 }]} />
      )}
    </Box>
  );
}
