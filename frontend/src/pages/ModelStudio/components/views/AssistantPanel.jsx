// Assistant (d21 "Assistant"): a chat bound to this model graph that explains problems and proposes changes; nothing
// changes until the user applies a proposal. Data: POST /assistant/conversations, POST .../messages, PATCH
// .../proposals/{id} (backend: core/features/assistant, Claude with read-only tools over the project). Proposals carry
// pipeline steps (stage configs), so from Model Studio they are shown and can be discarded, but applying them belongs to
// the Pipeline Canvas. Without a Claude API key the backend answers 503 and the message says so.
import { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Alert, Box, Button, Chip, CircularProgress, IconButton, Link, TextField, Tooltip, Typography } from '@mui/material';
import { Send } from '@mui/icons-material';
import ViewFrame from '../../../../components/ui/ViewFrame';
import { errorText, plural } from './viewUtils.js';
import { patchProposal, startConversation, streamMessage } from '../../api.js';
import { pendingUserMessage, streamingText, withoutMessage, withProposal, withReply, withStreamedText } from '../../assistantMessages.js';
import Can from '../../../../components/ui/Can.jsx';

const ACTION_TONE = { add: 'success.main', update: 'info.main', remove: 'error.main' };

function Proposal({ p, onStatus }) {
  const problems = p.problems || [];
  const done = p.status !== 'pending';
  return (
    <Box sx={{ border: 1, borderColor: 'divider', borderStyle: done ? 'solid' : 'dashed', borderRadius: '8px', p: 1.25, display: 'flex', flexDirection: 'column', gap: 0.75, bgcolor: 'background.paper' }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <Typography sx={{ fontSize: 12, fontWeight: 600, flex: 1 }}>{p.title}</Typography>
        <Chip size="small" label={problems.length ? `Draft · ${plural(problems.length, 'problem')}` : p.status.replace('_', ' ')} color={problems.length ? 'error' : 'default'} variant="outlined" sx={{ height: 20, fontSize: 10 }} />
      </Box>
      {(p.steps || []).map((s) => (
        <Box key={s.id} sx={{ display: 'flex', alignItems: 'center', gap: 0.75, fontSize: 12 }}>
          <Box component="span" sx={{ fontSize: 10, fontWeight: 700, color: ACTION_TONE[s.action], width: 46 }}>{s.action}</Box>
          <Typography noWrap sx={{ fontSize: 12, flex: 1 }}>{s.name}</Typography>
          <Typography variant="caption" color="text.secondary">{s.type}</Typography>
        </Box>
      ))}
      {problems.map((x, i) => (
        <Typography key={i} variant="caption" sx={{ color: x.severity === 'error' ? 'error.main' : 'warning.main' }}>{x.step_id}: {x.message}</Typography>
      ))}
      {p.rationale && <Typography variant="caption" color="text.secondary">{p.rationale}</Typography>}
      {!done && (
        <Box sx={{ display: 'flex', gap: 1 }}>
          <Tooltip title="These are pipeline steps: apply them on the Pipeline Canvas">
            <span><Button size="small" variant="contained" disabled>Apply</Button></span>
          </Tooltip>
          <Can action="write" what="use the assistant"><Button size="small" variant="outlined" onClick={() => onStatus(p, 'discarded')}>Discard</Button></Can>
        </Box>
      )}
    </Box>
  );
}

function Message({ m, onStatus, onSuggest }) {
  const navigate = useNavigate();
  const user = m.role === 'user';
  return (
    <Box sx={{ alignSelf: user ? 'flex-end' : 'stretch', maxWidth: user ? '85%' : '100%', display: 'flex', flexDirection: 'column', gap: 0.75 }}>
      <Box sx={{ px: 1.25, py: 0.75, borderRadius: '10px', bgcolor: user ? 'primary.main' : 'action.hover', color: user ? 'primary.contrastText' : 'text.primary' }}>
        <Typography sx={{ fontSize: 12.5, whiteSpace: 'pre-wrap' }}>{m.text}</Typography>
      </Box>
      {(m.proposals || []).map((p) => <Proposal key={p.id} p={p} onStatus={onStatus} />)}
      {(m.based_on || []).map((e, i) => (
        <Typography key={i} variant="caption" color="text.secondary">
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

export default function AssistantPanel({ onClose, pkg, graphId, selection }) {
  const [conv, setConv] = useState(null);
  const [messages, setMessages] = useState([]);
  const [text, setText] = useState('');
  const [busy, setBusy] = useState(true);
  const [notice, setNotice] = useState(null);
  const end = useRef(null);
  const context = { kind: 'model_graph', pipeline: null, graph_id: graphId || null, dataset_ids: null };

  useEffect(() => {
    let alive = true;
    startConversation({ kind: 'model_graph', pipeline: null, graph_id: graphId || null, dataset_ids: null })
      .then((c) => {
        if (!alive) return;
        setConv(c);
        setMessages(c.messages || []);
      })
      .catch((err) => alive && setNotice({ severity: 'error', text: errorText(err) }))
      .finally(() => alive && setBusy(false));
    return () => {
      alive = false;
    };
  }, [graphId]);
  useEffect(() => {
    end.current?.scrollIntoView({ block: 'end' });
  }, [messages]);

  const send = (body) => {
    const t = (body ?? text).trim();
    if (!t || !conv) return;
    setText('');
    setBusy(true);
    setNotice(null);
    const pending = pendingUserMessage(t);
    setMessages((ms) => [...ms, pending]);
    let streamed = '';
    streamMessage(conv.id, { text: t, context, focus_step: selection || null }, (event, data) => {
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
        setNotice({ severity: 'error', text: errorText(err) });
      })
      .finally(() => setBusy(false));
  };

  const setStatus = (p, status) =>
    patchProposal(conv.id, p.id, { status, applied_step_ids: null })
      .then((r) => {
        setMessages((ms) => withProposal(ms, r));
      })
      .catch((err) => setNotice({ severity: 'error', text: errorText(err) }));

  return (
    <ViewFrame panel width={400} onClose={onClose} title="Assistant" subtitle={`Proposals only, you approve · ${conv?.title || pkg.name}`}>
      <Box sx={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
        <Box sx={{ flex: 1, overflowY: 'auto', p: 1.5, display: 'flex', flexDirection: 'column', gap: 1.5 }}>
          {!messages.length && !busy && (
            <Typography variant="body2" color="text.secondary">
              Ask about this graph: why a node is red, how to make it smaller, or describe a goal.
              {selection ? ` Questions are about the selected node "${selection}".` : ''}
            </Typography>
          )}
          {messages.map((m) => <Message key={m.id} m={m} onStatus={setStatus} onSuggest={send} />)}
          {busy && streamingText(messages) === null && <CircularProgress size={16} />}
          {notice && <Alert severity={notice.severity}>{notice.text}</Alert>}
          <div ref={end} />
        </Box>
        <Box sx={{ borderTop: 1, borderColor: 'divider', p: 1.25, display: 'flex', gap: 0.75, alignItems: 'flex-end' }}>
          <TextField
            size="small"
            fullWidth
            multiline
            maxRows={5}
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
    </ViewFrame>
  );
}
