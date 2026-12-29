// The list pane of a list-and-detail screen: a full-height column between the sidebar and the content, with its own
// 52 px header (title and small actions), a scrolling body and an optional footer (`footerSx` restyles its box, e.g. a
// borderless button at the bottom). `subtitle` is a grey line under the title. Navigation places it.
import { useContext, useEffect } from 'react';
import { createPortal } from 'react-dom';
import { Box, Typography } from '@mui/material';
import { PageChromeContext } from './pageChrome';

export const LIST_PANE_WIDTH = 250;

export default function ListPane({ title, subtitle, actions, footer, footerSx, width = LIST_PANE_WIDTH, children }) {
  const chrome = useContext(PageChromeContext);
  const setListWidth = chrome?.setListWidth;
  useEffect(() => {
    if (!setListWidth) return undefined;
    setListWidth(width);
    return () => setListWidth(0);
  }, [setListWidth, width]);
  if (!chrome?.listSlot) return null;
  return createPortal(
    <Box sx={{ display: 'flex', flexDirection: 'column', height: '100%', minHeight: 0 }}>
      <Box sx={{ height: 52, flexShrink: 0, display: 'flex', alignItems: 'center', gap: 1, px: 1.75, borderBottom: 1, borderColor: 'divider', boxSizing: 'border-box' }}>
        <Box sx={{ display: 'flex', flexDirection: 'column', flexGrow: 1, minWidth: 0 }}>
          <Typography component="h2" sx={{ fontSize: 13, fontWeight: 600, lineHeight: 'normal' }} noWrap>{title}</Typography>
          {subtitle && <Typography component="div" sx={{ fontSize: 12, lineHeight: 'normal', color: 'text.secondary' }} noWrap>{subtitle}</Typography>}
        </Box>
        {actions}
      </Box>
      <Box sx={{ flexGrow: 1, overflowY: 'auto', p: 1 }}>{children}</Box>
      {footer && <Box sx={{ flexShrink: 0, p: 1.25, borderTop: 1, borderColor: 'divider', ...footerSx }}>{footer}</Box>}
    </Box>,
    chrome.listSlot,
  );
}
