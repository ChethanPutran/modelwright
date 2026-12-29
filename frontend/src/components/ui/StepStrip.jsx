// A run's steps in a row, joined by lines: a status mark, the step name and a short line under it.
// steps: [{ key, name, sub, status }] (status as in status.js). look="design": the designs' strip, where a skipped
// step is a light grey mark with grey text, each step's line takes its status colour and the last keeps an empty line.
import { Box, Typography } from '@mui/material';
import { TONE_COLOR, statusTone } from './status';

const MARK = { success: '✓', error: '!', info: '●', warning: '■', neutral: '–' };
// Design look: mark fill, name colour and joining line per tone.
const DESIGN = {
  success: ['success.main', 'text.primary', 'success.main'],
  error: ['error.main', 'error.main', 'line.control'],
  neutral: ['line.skipped', 'text.secondary', 'divider'],
};

export default function StepStrip({ steps, look }) {
  const design = look === 'design';
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', fontSize: 12, lineHeight: design ? 'normal' : undefined, overflowX: { xs: 'auto', md: 'visible' } }} role="list" aria-label="Steps">
      {steps.map((s, i) => {
        const tone = statusTone(s.status);
        const [fill, nameColor, line] = DESIGN[tone] || DESIGN.neutral;
        const last = i === steps.length - 1;
        return (
          <Box key={s.key} role="listitem" sx={{ display: 'flex', alignItems: 'center', gap: '6px', flex: { xs: '1 0 auto', md: '1 1 0' }, maxWidth: { xs: 220, md: 'none' }, minWidth: 0 }}>
            <Box component="span" aria-hidden sx={{ width: 20, height: 20, flex: '0 0 20px', borderRadius: '50%', bgcolor: design ? fill : TONE_COLOR[tone], color: 'background.paper', fontSize: 12, fontWeight: 700, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              {MARK[tone]}
            </Box>
            {design ? (
              <Box sx={{ display: 'flex', flexDirection: 'column', minWidth: 0 }}>
                <Box component="span" sx={{ fontWeight: 600, color: nameColor }}>{s.name}</Box>
                {s.sub && <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>{s.sub}</Box>}
              </Box>
            ) : (
              <Box sx={{ minWidth: 0 }}>
                <Typography noWrap sx={{ fontSize: 12, fontWeight: 600, color: tone === 'error' ? 'error.main' : 'text.primary' }}>{s.name}</Typography>
                {s.sub && <Typography noWrap variant="caption" component="div" sx={{
                  color: "text.secondary"
                }}>{s.sub}</Typography>}
              </Box>
            )}
            {design
              ? <Box sx={{ flexGrow: 1, height: 2, mx: '8px', bgcolor: last ? 'transparent' : line }} />
              : !last && <Box sx={{ flexGrow: 1, height: 2, mx: 1, minWidth: 12, bgcolor: tone === 'success' ? 'success.main' : 'divider' }} />}
          </Box>
        );
      })}
    </Box>
  );
}
