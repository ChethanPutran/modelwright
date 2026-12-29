// The frame of a sub-screen opened from a page: a large dialog (or a side panel next to the canvas) with a 52 px toolbar
// holding the title and the actions. `screen` instead fills the page
// like a screen of its own: the title goes in the window toolbar (with `beside` next to it), as the designs draw it with
// no Close button; Escape calls `onClose` (pages also put the screen in the URL, so Back leaves it).
import { useEffect } from 'react';
import { Box, Dialog, Drawer, IconButton, Tooltip, Typography } from '@mui/material';
import PageHeading from './PageHeading';
import { Close } from '@mui/icons-material';

const TOOLBAR = 52;

function Header({ title, subtitle, actions, onClose }) {
  return (
    <Box
      sx={{
        height: TOOLBAR, flexShrink: 0, display: 'flex', alignItems: 'center', gap: 1, px: 2,
        borderBottom: 1, borderColor: 'divider',
      }}
    >
      <Box sx={{ display: 'flex', flexDirection: 'column', minWidth: 0, mr: 1 }}>
        <Typography noWrap sx={{ fontSize: 13, fontWeight: 600 }}>{title}</Typography>
        {subtitle && <Typography noWrap variant="caption" sx={{
          color: "text.secondary"
        }}>{subtitle}</Typography>}
      </Box>
      <Box sx={{ flex: 1 }} />
      {actions}
      <Tooltip title="Close">
        <IconButton size="small" onClick={onClose} aria-label="Close">
          <Close fontSize="small" />
        </IconButton>
      </Tooltip>
    </Box>
  );
}

export default function ViewFrame({
  open = true, onClose, title, subtitle, actions, panel = false, width = 380, screen = false, beside = null, children,
}) {
  useEffect(() => {
    if (!screen || !onClose) return undefined;
    const onKey = (e) => {
      if (e.key === 'Escape' && !e.defaultPrevented && !document.querySelector('.MuiDialog-root, .MuiPopover-root')) onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [screen, onClose]);
  if (screen) {
    return (
      <Box sx={{ m: '-18px -20px', height: { xs: 'auto', md: 'var(--page-height, calc(100dvh - 52px))' }, display: 'flex', flexDirection: { xs: 'column', md: 'row' }, bgcolor: 'background.paper', position: 'relative', minHeight: 480, lineHeight: 'normal' }}>
        <PageHeading title={title} subtitle={subtitle} beside={beside}>
          {actions}
        </PageHeading>
        {children}
      </Box>
    );
  }
  if (panel) {
    // A side panel keeps the page behind it usable; the window toolbar stays visible above it.
    return (
      <Drawer
        anchor="right"
        variant="persistent"
        open={open}
        slotProps={{ paper: { sx: { width, maxWidth: '100vw', top: TOOLBAR, height: `calc(100% - ${TOOLBAR}px)`, display: 'flex', flexDirection: 'column' } } }}
      >
        <Header title={title} subtitle={subtitle} actions={actions} onClose={onClose} />
        <Box sx={{ flex: 1, minHeight: 0, overflowY: 'auto' }}>{children}</Box>
      </Drawer>
    );
  }
  return (
    <Dialog
      open={open}
      onClose={onClose}
      maxWidth={false}
      slotProps={{
        paper: {
          sx: { width: { xs: 'calc(100vw - 16px)', sm: 'calc(100vw - 48px)' }, height: { xs: 'calc(100dvh - 16px)', sm: 'calc(100dvh - 48px)' }, maxWidth: 'none', maxHeight: 'none', m: { xs: 1, sm: 3 }, borderRadius: '12px', display: 'flex', flexDirection: 'column' },
        },
      }}
    >
      <Header title={title} subtitle={subtitle} actions={actions} onClose={onClose} />
      <Box sx={{ flex: 1, minHeight: 0, display: 'flex' }}>{children}</Box>
    </Dialog>
  );
}
