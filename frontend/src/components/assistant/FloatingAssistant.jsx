// The assistant on every screen: a round button in the bottom-right corner that opens a chat over the page. The chat
// stays open from screen to screen and tells the assistant which one is showing; it goes on after a reload (one
// conversation per project and browser tab). Drafted steps are applied on the Pipeline Canvas, which opens the same
// conversation.
import { useState } from 'react';
import { Alert, Box, Fab, IconButton, Paper, Tooltip, Typography } from '@mui/material';
import { AddCommentOutlined, Close } from '@mui/icons-material';
import { useLocation, useNavigate } from 'react-router-dom';
import DesignIcon from '../ui/DesignIcon';
import usePermissions from '../../hooks/usePermissions.js';
import { projectStorageKey } from '../../services/project.js';
import AssistantConversation from './AssistantConversation.jsx';
import { usePageAssistantStore } from './pageAssistant.js';
import { pageContext } from './pageContext.js';

const CONVERSATION_KEY = 'modelwright.assistantConversation';
const EDGE = 20;
const BUTTON = 44;

const savedConversation = () => {
  try {
    return window.sessionStorage.getItem(projectStorageKey(CONVERSATION_KEY));
  } catch {
    return null;
  }
};
const saveConversation = (id) => {
  try {
    if (id) window.sessionStorage.setItem(projectStorageKey(CONVERSATION_KEY), id);
    else window.sessionStorage.removeItem(projectStorageKey(CONVERSATION_KEY));
  } catch {
    /* storage disabled: the conversation lasts until the page closes */
  }
};

/** `title` is the open screen's; `right` is the width of its inspector pane, which the button keeps clear of. */
export default function FloatingAssistant({ title, right = 0 }) {
  const { pathname, search } = useLocation();
  const navigate = useNavigate();
  const { can, reason } = usePermissions();
  const page = usePageAssistantStore();
  const [open, setOpen] = useState(false);
  const [started, setStarted] = useState(false); // stays mounted once opened, so closing it does not stop a reply
  const [chat, setChat] = useState(0);
  if (page.shown) return null;

  const allowed = can('write');
  const toggle = () => {
    if (!open && page.open && allowed) {
      page.open();
      return;
    }
    setStarted(true);
    setOpen((v) => !v);
  };
  const startOver = () => {
    saveConversation(null);
    setChat((n) => n + 1);
  };
  const place = { position: 'fixed', right: { xs: EDGE, lg: right + EDGE }, zIndex: (t) => t.zIndex.drawer + 2 };

  return (
    <>
      {started && (
        <Paper
          role="dialog"
          aria-label="Assistant"
          elevation={8}
          onKeyDown={(e) => { if (e.key === 'Escape') setOpen(false); }}
          sx={{
            ...place, display: open ? 'flex' : 'none', flexDirection: 'column', bottom: EDGE + BUTTON + 12, overflow: 'hidden',
            width: 380, maxWidth: `calc(100vw - ${2 * EDGE}px)`, height: 560, maxHeight: `calc(100dvh - ${EDGE + BUTTON + 24}px)`,
            borderRadius: '12px', border: 1, borderColor: 'divider',
          }}
        >
          <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px', px: '14px', height: 44, flexShrink: 0, borderBottom: 1, borderColor: 'divider' }}>
            <DesignIcon name="sparkle" size={16} color="assistant.mark" />
            <Typography component="h2" sx={{ fontSize: 13, fontWeight: 600, flexGrow: 1 }}>Assistant</Typography>
            {allowed && (
              <Tooltip title="New chat">
                <IconButton size="small" aria-label="New chat" onClick={startOver}><AddCommentOutlined sx={{ fontSize: 16 }} /></IconButton>
              </Tooltip>
            )}
            <IconButton size="small" aria-label="Close the assistant" onClick={() => setOpen(false)}><Close sx={{ fontSize: 16 }} /></IconButton>
          </Box>
          {allowed ? (
            <AssistantConversation
              key={chat}
              resumeId={savedConversation()}
              onConversation={saveConversation}
              context={pageContext({ pathname, search, title, pipeline: page.pipeline })}
              hint="Ask about this screen, your runs and data, or how to do something. Describe a goal to get a draft pipeline."
              onApply={(id) => navigate(`/dashboard?tab=builder&assistant=${encodeURIComponent(id)}`)}
              focused={open}
            />
          ) : <Alert severity="info" sx={{ m: 1.5 }}>{reason('write', 'use the assistant')}</Alert>}
        </Paper>
      )}
      <Tooltip title={open ? '' : 'Ask the assistant'} placement="left">
        <Fab
          size="small"
          aria-label={open ? 'Hide the assistant' : 'Ask the assistant'}
          aria-expanded={open}
          onClick={toggle}
          sx={{
            ...place, bottom: EDGE, width: BUTTON, height: BUTTON, bgcolor: 'background.paper', border: 1, borderColor: 'assistant.border',
            '&:hover': { bgcolor: 'assistant.tint' },
          }}
        >
          {open ? <Close sx={{ fontSize: 20 }} /> : <DesignIcon name="sparkle" size={22} color="assistant.mark" />}
        </Fab>
      </Tooltip>
    </>
  );
}
