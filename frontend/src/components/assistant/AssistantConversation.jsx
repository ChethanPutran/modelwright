// A conversation with the assistant: its messages with their drafts and evidence, and the message box. Used by the
// floating chat of every screen and by Model Studio's Assistant view. Data: POST /assistant/conversations, POST
// .../messages/stream, PATCH .../proposals/{id}. Without the plugin the server answers 501, without a model 503.
import { useEffect, useRef, useState } from 'react';
import { Link as RouterLink, useNavigate } from 'react-router-dom';
import { Alert, Box, Button, Chip, CircularProgress, IconButton, Link, TextField, Tooltip, Typography } from '@mui/material';
import { Send } from '@mui/icons-material';
import Can from '../ui/Can.jsx';
import ReplyText from './ReplyText.jsx';
import { errorText } from '../../utils/plannedAction';
import { plural } from '../../pages/ModelStudio/components/views/viewUtils.js';
import { getConversation, patchProposal, startConversation, streamMessage } from '../../pages/ModelStudio/api.js';
import { pendingUserMessage, streamingText, withoutMessage, withProposal, withReply, withStreamedText } from '../../pages/ModelStudio/assistantMessages.js';
import usePermissions from '../../hooks/usePermissions.js';

// Where a refusal is put right.
const REMEDY = { 501: { to: '/plugins', label: 'Open Plugins' }, 503: { to: '/settings', label: 'Open Settings' } };

const ACTION_TONE = { add: 'success.main', update: 'info.main', remove: 'error.main' };

function Proposal({ p, onStatus, onApply }) {
  const problems = p.problems || [];
  const done = p.status !== 'pending';
  return (
    <Box sx={{ border: 1, borderColor: 'divider', borderStyle: done ? 'solid' : 'dashed', borderRadius: '8px', p: 1.25, display: 'flex', flexDirection: 'column', gap: 0.75, bgcolor: 'background.paper' }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <Typography sx={{ fontSize: 12, fontWeight: 600, flex: 1 }}>{p.title}</Typography>
        <Chip size="small" label={problems.length ? `Draft · ${plural(problems.length, 'problem')}` : p.status.replace('_', ' ')} color={problems.length ? 'error' : 'default'} variant="outlined" sx={{ height: 20, fontSize: 11 }} />
      </Box>
      {(p.steps || []).map((s) => (
        <Box key={s.id} sx={{ display: 'flex', alignItems: 'center', gap: 0.75, fontSize: 12 }}>
          <Box component="span" sx={{ fontSize: 11, fontWeight: 700, color: ACTION_TONE[s.action], width: 46 }}>{s.action}</Box>
          <Typography noWrap sx={{ fontSize: 12, flex: 1 }}>{s.name}</Typography>
          <Typography variant="caption" sx={{
            color: "text.secondary"
          }}>{s.type}</Typography>
        </Box>
      ))}
      {problems.map((x, i) => (
        <Typography key={i} variant="caption" sx={{ color: x.severity === 'error' ? 'error.main' : 'warning.main' }}>{x.step_id}: {x.message}</Typography>
      ))}
      {p.rationale && <Typography variant="caption" sx={{
        color: "text.secondary"
      }}>{p.rationale}</Typography>}
      {!done && (
        <Box sx={{ display: 'flex', gap: 1 }}>
          {onApply ? (
            <Button size="small" variant="contained" title="Opens this chat beside the canvas, where you accept its steps" onClick={onApply}>Open on the canvas</Button>
          ) : (
            <Tooltip title="These are pipeline steps: apply them on the Pipeline Canvas">
              <span><Button size="small" variant="contained" disabled>Apply</Button></span>
            </Tooltip>
          )}
          <Can action="write" what="use the assistant"><Button size="small" variant="outlined" onClick={() => onStatus(p, 'discarded')}>Discard</Button></Can>
        </Box>
      )}
    </Box>
  );
}

function Message({ m, onStatus, onSuggest, onApply }) {
  const navigate = useNavigate();
  const user = m.role === 'user';
  return (
    <Box sx={{ alignSelf: user ? 'flex-end' : 'stretch', maxWidth: user ? '85%' : '100%', display: 'flex', flexDirection: 'column', gap: 0.75 }}>
      <Box sx={{ px: 1.25, py: 0.75, borderRadius: '10px', bgcolor: user ? 'primary.fill' : 'action.hover', color: user ? 'primary.contrastText' : 'text.primary' }}>
        {user
          ? <Typography sx={{ fontSize: 12.5, whiteSpace: 'pre-wrap' }}>{m.text}</Typography>
          : <ReplyText text={m.text} sx={{ fontSize: 12.5 }} />}
      </Box>
      {(m.proposals || []).map((p) => <Proposal key={p.id} p={p} onStatus={onStatus} onApply={onApply} />)}
      {(m.based_on || []).map((e, i) => (
        <Typography key={i} variant="caption" sx={{
          color: "text.secondary"
        }}>
          Based on: {e.label}
          {e.files?.length > 0 && <> · <Link component="button" variant="caption" onClick={() => navigate('/datasets')}>Show Files</Link></>}
        </Typography>
      ))}
      {(m.suggestions || []).length > 0 && (
        <Box sx={{ display: 'flex', gap: 0.5, flexWrap: 'wrap' }}>
          {m.suggestions.map((s) => <Chip key={s} size="small" variant="outlined" label={s} onClick={() => onSuggest(s)} />)}
        </Box>
      )}
    </Box>
  );
}

/** The conversation to go on with, or a new one when there is none or it is gone. */
async function openConversation(resumeId, context) {
  if (resumeId) {
    try {
      return await getConversation(resumeId);
    } catch (err) {
      if (err?.httpStatus !== 404) throw err;
    }
  }
  return startConversation(context);
}

/**
 * `context` is sent with every message (contract AssistantContext); `resumeId` goes on with an earlier conversation and
 * `onConversation(id)` reports the open one. `onApply(id)` opens a draft where it can be applied. `focused`: the chat
 * was just shown. Give it another `key` to start over.
 */
export default function AssistantConversation({ context, resumeId = null, focusStep = null, hint, onConversation, onApply, focused = false }) {
  const [conv, setConv] = useState(null);
  const [messages, setMessages] = useState([]);
  const [text, setText] = useState('');
  const [busy, setBusy] = useState(true);
  const [notice, setNotice] = useState(null);
  const end = useRef(null);
  const input = useRef(null);
  const admin = usePermissions().can('admin', true); // Plugins and Settings, the remedies, are admin screens
  const fail = (err) => setNotice({ text: errorText(err), remedy: admin ? REMEDY[err?.httpStatus] : undefined });

  useEffect(() => {
    let alive = true;
    openConversation(resumeId, context)
      .then((c) => {
        if (!alive) return;
        setConv(c);
        setMessages(c.messages || []);
        onConversation?.(c.id);
      })
      .catch((err) => alive && fail(err))
      .finally(() => alive && setBusy(false));
    return () => {
      alive = false;
    };
    // Once per mount: later screens change the context of the next message, not the conversation.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  useEffect(() => {
    end.current?.scrollIntoView({ block: 'end' });
  }, [messages, focused]);
  useEffect(() => {
    if (focused) input.current?.focus();
  }, [focused]);

  const send = (body) => {
    const t = (body ?? text).trim();
    if (!t || !conv || busy) return;
    setText('');
    setBusy(true);
    setNotice(null);
    const pending = pendingUserMessage(t);
    setMessages((ms) => [...ms, pending]);
    let streamed = '';
    streamMessage(conv.id, { text: t, context, focus_step: focusStep }, (event, data) => {
      if (event !== 'text') return;
      streamed += data.text;
      setMessages((ms) => withStreamedText(ms, streamed));
    })
      .then((reply) => {
        setMessages((ms) => withReply(ms, pending.id, reply));
      })
      .catch((err) => {
        // Nothing was stored: the question goes back into the box so it can be sent again.
        setMessages((ms) => withoutMessage(ms, pending.id));
        setText(t);
        fail(err);
      })
      .finally(() => setBusy(false));
  };

  const setStatus = (p, status) =>
    patchProposal(conv.id, p.id, { status, applied_step_ids: null })
      .then((r) => {
        setMessages((ms) => withProposal(ms, r));
      })
      .catch(fail);

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', height: '100%', minHeight: 0 }}>
      <Box sx={{ flex: 1, overflowY: 'auto', p: 1.5, display: 'flex', flexDirection: 'column', gap: 1.5 }}>
        {!messages.length && !busy && !notice && <Typography variant="body2" sx={{
          color: "text.secondary"
        }}>{hint}</Typography>}
        {messages.map((m) => <Message key={m.id} m={m} onStatus={setStatus} onSuggest={send} onApply={onApply && (() => onApply(conv.id))} />)}
        {busy && streamingText(messages) === null && <CircularProgress size={16} />}
        {notice && (
          <Alert severity="error">
            {notice.text}
            {notice.remedy && <> <Link component={RouterLink} to={notice.remedy.to}>{notice.remedy.label}</Link></>}
          </Alert>
        )}
        <div ref={end} />
      </Box>
      <Box sx={{ borderTop: 1, borderColor: 'divider', p: 1.25, display: 'flex', gap: 0.75, alignItems: 'flex-end' }}>
        <TextField
          size="small"
          fullWidth
          multiline
          maxRows={5}
          inputRef={input}
          placeholder="Ask or describe a goal…"
          slotProps={{ htmlInput: { 'aria-label': 'Message' } }}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              send();
            }
          }}
        />
        <Can action="write" what="use the assistant"><IconButton color="primary" aria-label="Send" disabled={!text.trim() || busy || !conv} onClick={() => send()}><Send fontSize="small" /></IconButton></Can>
      </Box>
    </Box>
  );
}
