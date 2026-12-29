// The designs' tinted note: a rounded box in a tone (info blue, warning amber, neutral grey) with optional leading
// mark and a trailing action. Light-mode tints are the design's; dark mode derives them from the palette.
import { Box } from '@mui/material';
import { alpha, useTheme } from '@mui/material/styles';

const LIGHT = {
  info: ['#E8F1FF', '#0058B8', '#0058B8'],
  warning: ['#FFF4E5', '#8A3D00', '#B25000'],
  neutral: ['#F7F7F9', '#636366', '#636366'],
};

export default function Callout({ tone = 'info', mark, action, children, sx }) {
  const theme = useTheme();
  const [bg, fg, markColor] = theme.palette.mode === 'light'
    ? LIGHT[tone] || LIGHT.info
    : tone === 'neutral'
      ? [alpha(theme.palette.text.secondary, 0.12), theme.palette.text.secondary, theme.palette.text.secondary]
      : [alpha(theme.palette[tone].main, 0.16), theme.palette[tone].main, theme.palette[tone].main];
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: '10px', p: '10px 12px', borderRadius: 2, bgcolor: bg, color: fg, fontSize: 12, lineHeight: 'normal', ...sx }}>
      {mark && <Box component="span" aria-hidden sx={{ color: markColor }}>{mark}</Box>}
      <Box sx={{ flexGrow: 1, minWidth: 0 }}>{children}</Box>
      {action && <Box sx={{ flexShrink: 0, maxWidth: '40%' }}>{action}</Box>}
    </Box>
  );
}
