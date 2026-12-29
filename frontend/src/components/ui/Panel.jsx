// A titled, outlined section of a screen, with optional actions on the right of its title. `variant="card"` is the
// design's .card: 14 px 16 px padding, a 10 px gap between the title row and each child, and line-height normal.
// `headerSx` styles the title row.
import { Box, Paper, Typography } from '@mui/material';

export default function Panel({ title, actions, children, sx, bodySx, headerSx, variant = 'default' }) {
  const card = variant === 'card';
  const head = (title || actions) && (
    <Box sx={{ display: 'flex', flexWrap: { xs: 'wrap', lg: 'nowrap' }, alignItems: 'center', gap: 1, ...(card ? {} : { px: 2, pt: 1.5, pb: 1 }), ...headerSx }}>
      <Typography sx={{ fontSize: 13, fontWeight: 600, flexGrow: 1, ...(card ? { lineHeight: 'normal' } : {}) }}>{title}</Typography>
      {actions}
    </Box>
  );
  if (card) {
    return (
      <Paper variant="outlined" sx={{ borderRadius: '10px', p: '14px 16px', display: 'flex', flexDirection: 'column', gap: '10px', minWidth: 0, overflowX: { xs: 'auto', lg: 'visible' }, lineHeight: 'normal', ...sx }}>
        {head}
        {bodySx ? <Box sx={bodySx}>{children}</Box> : children}
      </Paper>
    );
  }
  return (
    <Paper variant="outlined" sx={{ borderRadius: '10px', overflow: 'hidden', ...sx }}>
      {head}
      <Box sx={{ px: 2, pb: 1.5, overflowX: { xs: 'auto', lg: 'visible' }, ...bodySx }}>{children}</Box>
    </Paper>
  );
}
