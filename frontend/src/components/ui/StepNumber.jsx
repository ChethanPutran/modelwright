// A numbered circle for ordered steps (a template's flow, an automation's actions, a checklist, a wizard).
// `state`: 'todo' (outlined), 'current' (filled accent) or 'done' (green check); 'plain' is a soft accent disc,
// 'tint' the designs' pale-blue disc with dark-blue digits; 'next' an accent ring, 'idle' a faint grey ring (checklists).
import { Box } from '@mui/material';
import { alpha } from '@mui/material/styles';
import { Check } from '@mui/icons-material';

const LOOK = {
  plain: { bgcolor: (t) => alpha(t.palette.primary.main, 0.16), color: 'primary.main', border: 0 },
  tint: { bgcolor: 'background.tint', color: 'info.main', border: 0 },
  next: { bgcolor: 'transparent', color: 'primary.main', border: 1.5, borderColor: 'primary.main' },
  idle: { bgcolor: 'transparent', color: 'home.textStrong', border: 1.5, borderColor: 'home.faint' },
  todo: { bgcolor: 'transparent', color: 'home.textStrong', border: 1.5, borderColor: 'text.disabled' },
  current: { bgcolor: 'primary.fill', color: 'primary.contrastText', border: 0 },
  done: { bgcolor: 'success.main', color: 'success.contrastText', border: 0 },
};

export default function StepNumber({ n, state = 'plain', size = 20 }) {
  return (
    <Box
      component="span"
      aria-hidden
      sx={{
        width: size, height: size, flex: `0 0 ${size}px`, borderRadius: '50%', boxSizing: 'border-box',
        display: 'inline-flex', alignItems: 'center', justifyContent: 'center',
        fontSize: size > 22 ? 12 : 10, fontWeight: 700, borderStyle: 'solid', ...LOOK[state],
      }}
    >
      {state === 'done' ? <Check sx={{ fontSize: size * 0.65 }} /> : n}
    </Box>
  );
}
