// The palette of a canvas screen (stages, components, steps). From `md` up it is the column the page draws; below, a
// button over the canvas opens it as a sheet from the bottom, so the canvas keeps the window's width. `children` gets a
// function that closes the sheet (it does nothing beside the canvas).
import { useState } from 'react';
import { Box, Button, Drawer, useMediaQuery, useTheme } from '@mui/material';

const nothing = () => {};

export default function PaletteSheet({ label, children }) {
  const narrow = useMediaQuery(useTheme().breakpoints.down('md'));
  const [open, setOpen] = useState(false);
  if (!narrow) return children(nothing);
  const close = () => setOpen(false);
  return (
    <Box sx={{ flexShrink: 0, p: '8px 12px', borderBottom: 1, borderColor: 'divider', bgcolor: 'background.inspector' }}>
      <Button fullWidth variant="outlined" aria-haspopup="dialog" onClick={() => setOpen(true)}>{label}</Button>
      <Drawer
        anchor="bottom" open={open} onClose={close}
        slotProps={{ paper: { 'aria-label': label, sx: {
          height: '70dvh', borderRadius: '12px 12px 0 0', bgcolor: 'background.inspector', borderRight: 0,
          // The palette fills the sheet instead of its column width.
          '&& > *': { flex: '1 1 auto', width: '100%', minHeight: 0, borderRight: 0 },
          '&& [draggable], && [role=button]': { height: 'auto', minHeight: 40 },
        } } }}
      >
        {children(close)}
      </Drawer>
    </Box>
  );
}
