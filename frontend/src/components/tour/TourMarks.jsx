// The numbers that tie an instruction to the control it is about: a list of numbered instructions, and the same number on
// a ring around the control. Used by the product tour and the guided project.
import { Box } from '@mui/material';

function NumberDisc({ n, sx }) {
  return (
    <Box
      component="span"
      aria-hidden
      sx={{
        width: 20, height: 20, flex: '0 0 20px', borderRadius: '50%', bgcolor: 'primary.main', color: 'primary.contrastText',
        fontSize: 11, fontWeight: 700, lineHeight: '20px', textAlign: 'center', ...sx,
      }}
    >
      {n}
    </Box>
  );
}

// A numbered ring around a control of the page.
export function ControlMark({ n, rect }) {
  return (
    <Box
      aria-hidden
      data-tour-mark={n}
      sx={{ position: 'fixed', zIndex: 'modal', borderRadius: '9px', pointerEvents: 'none', boxSizing: 'border-box', border: 2, borderColor: 'primary.main' }}
      style={{ top: rect.top - 3, left: rect.left - 3, width: rect.width + 6, height: rect.height + 6 }}
    >
      <NumberDisc n={n} sx={{ position: 'absolute', left: -9, bottom: -11, boxShadow: 2 }} />
    </Box>
  );
}

// `marked`: per instruction, whether its number is on the page too. The others get a plain number.
export function HowTo({ how, marked }) {
  return (
    <Box component="ol" sx={{ listStyle: 'none', m: 0, mt: '12px', p: 0, display: 'flex', flexDirection: 'column', gap: '8px' }}>
      {how.map((h, i) => (
        <Box component="li" key={h.text} sx={{ display: 'flex', gap: '9px', fontSize: 13, lineHeight: '20px' }}>
          <NumberDisc n={i + 1} sx={marked[i] ? undefined : { bgcolor: 'background.tint', color: 'info.main' }} />
          <span>{h.text}</span>
        </Box>
      ))}
    </Box>
  );
}
