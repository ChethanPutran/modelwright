// The designs' select caret: a small grey "▾" in place of MUI's arrow icon (pass as a Select's IconComponent).
import { Box } from '@mui/material';

export default function SelectCaret({ className }) {
  return (
    <Box component="span" aria-hidden className={className} sx={{ fontSize: 12, lineHeight: '16px', color: (t) => `${t.palette.text.secondary} !important`, right: '9px !important', top: 'calc(50% - 7px) !important', pointerEvents: 'none' }}>
      ▾
    </Box>
  );
}
