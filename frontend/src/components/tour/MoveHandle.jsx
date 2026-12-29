// The top line of a tour or guide box: where the user is in it (`children`), and the grip to move the box by. The whole
// line can be dragged; the grip is a button, so the arrow keys move the box too.
import { Box, ButtonBase, Typography } from '@mui/material';
import { DragIndicator } from '@mui/icons-material';

export default function MoveHandle({ handle, children, sx }) {
  return (
    <Box {...handle} sx={{ display: 'flex', alignItems: 'center', gap: 1, cursor: 'grab', touchAction: 'none', userSelect: 'none', '&:active': { cursor: 'grabbing' }, ...sx }}>
      <Typography
        variant="caption"
        aria-live="polite"
        sx={{
          color: "text.secondary",
          flexGrow: 1
        }}>{children}</Typography>
      <ButtonBase aria-label="Move this box: drag it, or use the arrow keys" title="Drag to move" disableRipple
        sx={{ width: 28, height: 24, mr: '-6px', borderRadius: '6px', color: 'text.secondary', cursor: 'inherit', touchAction: 'none', '&.Mui-focusVisible': { outline: 2, outlineColor: 'primary.main' } }}>
        <DragIndicator sx={{ fontSize: 18, transform: 'rotate(90deg)' }} />
      </ButtonBase>
    </Box>
  );
}
