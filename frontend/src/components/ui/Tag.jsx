// A small grey tag (a stage a secret may be read by, a plugin's kind): 11 px text on a light grey, square-ish corners.
import { Box } from '@mui/material';

export default function Tag({ label, sx }) {
  return (
    <Box component="span" sx={{ fontSize: 12, px: '6px', py: '1px', borderRadius: '4px', bgcolor: 'background.track', color: 'text.primary', whiteSpace: 'nowrap', ...sx }}>
      {label}
    </Box>
  );
}
