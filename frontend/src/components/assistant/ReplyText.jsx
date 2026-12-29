// The text of an assistant reply. The Markdown renderer is loaded with the first reply, not with the app: every screen
// has the assistant button, few visits use it. Until then the text is shown as written.
import { Suspense, lazy } from 'react';
import { Box } from '@mui/material';

const Markdown = lazy(() => import('./Markdown.jsx'));

export default function ReplyText({ text, sx }) {
  return (
    <Suspense fallback={<Box sx={{ whiteSpace: 'pre-wrap', ...sx }}>{text}</Box>}>
      <Markdown text={text} sx={sx} />
    </Suspense>
  );
}
