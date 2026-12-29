// The run's steps on one timeline (the design's Step | Timeline | Time table): a dot per state, each step's bar over
// the run's span (to now plus the time the running step has left), how long it ran, and the compute unit or machine it
// ran on (D23 §11) under its name, linked to the machine's page.
import { useEffect, useRef } from 'react';
import { Box, Link } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import { machinePath } from '../../../navigation/objectRoutes';
import { timelineBars } from '../../../utils/format';
import { minutesSeconds, stepSeconds } from './runText';

const DOT = { completed: 'run.done', running: 'primary.main', paused: 'warning.main', failed: 'error.main' };
const grid = { display: 'grid', gridTemplateColumns: { xs: 'minmax(0, 1.4fr) minmax(0, 1fr) 64px', sm: '160px 1fr 90px' }, px: '14px', alignItems: 'center' };

// `highlight`: the node id of the step the address names (`?step=`, from a machine's history), marked and scrolled to.
export default function StepTable({ steps, etaSeconds, now, highlight = null }) {
  const marked = useRef(null);
  const found = Boolean(highlight) && steps.some((s) => s.node_id === highlight);
  useEffect(() => {
    if (found) marked.current?.scrollIntoView?.({ block: 'center', behavior: 'smooth' });
  }, [found, highlight]);
  const bars = timelineBars(steps, now, { until: etaSeconds ? now + etaSeconds * 1000 : undefined });
  return (
    <Box sx={{ border: 1, borderColor: 'divider', borderRadius: '10px', overflow: 'hidden' }} role="table" aria-label="Steps">
      <Box role="row" sx={{ ...grid, py: '8px', fontSize: 12, fontWeight: 600, color: 'text.secondary', bgcolor: 'background.subtle', borderBottom: 1, borderColor: 'divider' }}>
        <span>Step</span><span>Timeline</span><Box component="span" sx={{ textAlign: 'right' }}>Time</Box>
      </Box>
      {bars.map(({ step, left, width }) => {
        const dot = DOT[step.status] || 'line.frame';
        const secs = stepSeconds(step, now);
        return (
          <Box
            key={step.node_id}
            role="row"
            ref={step.node_id === highlight ? marked : undefined}
            aria-current={step.node_id === highlight ? 'true' : undefined}
            sx={{ ...grid, py: '7px', fontSize: 12, borderBottom: 1, borderColor: 'background.rowLine', bgcolor: step.node_id === highlight ? 'background.listSelected' : undefined }}
          >
            <Box component="span" sx={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              <Box component="span" sx={{ width: 8, height: 8, borderRadius: '50%', bgcolor: dot, flexShrink: 0 }} />
              <Box component="span" sx={{ minWidth: 0 }}>
                {step.name}
                {step.ran_on && (
                  <Box component="span" title={`Ran on ${step.ran_on}`} sx={{ display: 'block', fontSize: 12, color: 'text.secondary', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {/* Everyone may open it: a project member sees their own steps there (D28 §7). */}
                    <Link component={RouterLink} to={machinePath(step.ran_on)} underline="hover" color="inherit">{step.ran_on}</Link>
                  </Box>
                )}
              </Box>
            </Box>
            <Box component="span" sx={{ position: 'relative', height: 10, bgcolor: 'background.note', borderRadius: '5px' }}>
              {left !== null && (
                <Box component="span" sx={{ position: 'absolute', top: 0, height: 10, borderRadius: '5px', left: `${left}%`, width: `${width}%`, bgcolor: dot }} />
              )}
            </Box>
            <Box component="span" sx={{ textAlign: 'right', color: 'text.secondary' }}>{secs === null ? '—' : minutesSeconds(secs)}</Box>
          </Box>
        );
      })}
    </Box>
  );
}
