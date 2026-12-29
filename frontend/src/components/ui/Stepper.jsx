// A horizontal step indicator for a wizard: numbered circles joined by lines, done steps checked. On a phone only the
// current step shows its name.
import { Box, Typography } from '@mui/material';

// Done: green with a check; current: accent; to do: grey disc with a grey number (as the TaskWizard design draws them).
const MARK = {
  done: { bgcolor: 'success.main', color: 'success.contrastText' },
  current: { bgcolor: 'primary.fill', color: 'common.white' },
  todo: { bgcolor: 'background.track', color: 'text.primary' },
};

/** `steps`: labels; `active`: index of the current step. */
export default function Stepper({ steps, active }) {
  return (
    <Box component="ol" aria-label="Steps" sx={{ display: 'flex', alignItems: 'center', gap: 0.75, m: 0, p: 0, listStyle: 'none' }}>
      {steps.map((label, i) => {
        const state = i < active ? 'done' : i === active ? 'current' : 'todo';
        return (
          <Box component="li" key={label} aria-label={label} aria-current={i === active ? 'step' : undefined} sx={{ display: 'flex', alignItems: 'center', gap: 0.75, flex: { xs: i === active ? '1 1 auto' : '0 0 auto', sm: '1 1 0' }, minWidth: 0 }}>
            <Box component="span" aria-hidden sx={{ width: 22, height: 22, flex: '0 0 22px', borderRadius: '50%', fontSize: 12, fontWeight: 700, lineHeight: 'normal', display: 'flex', alignItems: 'center', justifyContent: 'center', ...MARK[state] }}>
              {state === 'done' ? '✓' : i + 1}
            </Box>
            <Typography noWrap sx={{ display: { xs: i === active ? 'block' : 'none', sm: 'block' }, fontSize: 12, lineHeight: 'normal', fontWeight: i === active ? 700 : 400, color: i > active ? 'text.secondary' : 'text.primary' }}>{label}</Typography>
            <Box sx={{ flexGrow: 1, height: '1px', bgcolor: i === steps.length - 1 ? 'transparent' : i < active ? 'success.main' : 'divider' }} />
          </Box>
        );
      })}
    </Box>
  );
}
