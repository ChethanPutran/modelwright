// The assistant's chat beside the pipeline canvas (Assistant design): a 340 px pane with the conversation, the drafted
// steps to accept one by one, the evidence a reply is based on, fixes to apply, follow-up chips and the message box.
// Nothing changes the pipeline until the user accepts or applies. Data: GET /assistant/conversations/{id},
// POST .../messages, PATCH .../proposals/{id} (contract in api/schemas/assistant.py).
import { useState } from 'react';
import { Box, Button, ButtonBase, Dialog, DialogActions, DialogContent, DialogTitle, InputBase, Typography } from '@mui/material';
import { DesignIcon, InspectorPane, smallButtonSx } from '../../../../components/ui';
import { MONO_STACK } from '../../../../components/Theme';
import ReplyText from '../../../../components/assistant/ReplyText.jsx';
import { latestSuggestions } from '../../../ModelStudio/assistantMessages.js';

export const ASSISTANT_WIDTH = 340;

const MARK = { done: ['✓', 'success.main'], problem: ['!', 'error.main'], open: ['○', 'text.tertiary'] };
// The reply's buttons keep the message's line height, as the design's native buttons do.
const REPLY_BUTTON_SX = { ...smallButtonSx, lineHeight: 'inherit' };
const CHIP_SX = { fontSize: 10, p: '1px 6px', borderRadius: '4px', lineHeight: 'inherit', fontFamily: 'inherit' };

function DraftSteps({ proposal, onAccept, onEdit }) {
  const accepted = new Set(proposal.applied_step_ids || []);
  const problemIds = new Set((proposal.problems || []).map((p) => p.step_id));
  return proposal.steps.map((step) => {
    const done = accepted.has(step.id) || proposal.status === 'applied';
    const open = proposal.status === 'pending' || proposal.status === 'partially_applied';
    const [mark, color] = MARK[done ? 'done' : problemIds.has(step.id) ? 'problem' : 'open'];
    return (
      <Box key={step.id} sx={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
        <Box component="span" sx={{ color, width: 12 }}>{mark}</Box>
        <Box component="span" sx={{ flexGrow: 1 }}>{step.name}</Box>
        <ButtonBase disabled={done || !open} onClick={() => onAccept(proposal, step)}
          sx={{ ...CHIP_SX, bgcolor: done ? 'assistant.accepted' : 'background.tint', color: done ? 'success.main' : 'info.main' }}>
          {done ? 'Accepted' : 'Accept'}
        </ButtonBase>
        <ButtonBase onClick={() => onEdit(step)} sx={{ ...CHIP_SX, border: 1, borderColor: 'control' }}>Edit</ButtonBase>
      </Box>
    );
  });
}

function AssistantReply({ message, onAccept, onEdit, onApplyFix, onShowFiles }) {
  const evidence = message.based_on || [];
  const files = evidence.filter((e) => e.files?.length);
  const fixes = (message.proposals || []).filter((p) => p.kind !== 'draft_pipeline' && p.status === 'pending');
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '6px', bgcolor: 'background.paper', border: 1, borderColor: 'divider', p: '9px 11px', borderRadius: '12px 12px 12px 3px' }}>
      <ReplyText text={message.text} />
      {(message.proposals || []).filter((p) => p.kind === 'draft_pipeline').map((p) => (
        <Box key={p.id} sx={{ display: 'contents' }}>
          <DraftSteps proposal={p} onAccept={onAccept} onEdit={onEdit} />
          {p.rationale && <Box component="span" sx={{ color: 'text.secondary' }}>{p.rationale}</Box>}
        </Box>
      ))}
      {evidence.filter((e) => !e.files?.length).map((e) => (
        <Box key={e.label} component="span" sx={{ fontSize: 11, color: 'assistant.text', bgcolor: 'assistant.tint', p: '4px 8px', borderRadius: '6px' }}>{`Based on: ${e.label}`}</Box>
      ))}
      {(fixes.length > 0 || files.length > 0) && (
        <Box sx={{ display: 'flex', gap: '6px' }}>
          {fixes.map((p) => <Button key={p.id} variant="contained" title={p.title} onClick={() => onApplyFix(p)} sx={REPLY_BUTTON_SX}>Apply Fix</Button>)}
          {files.map((e) => <Button key={e.label} variant="outlined" title={e.label} onClick={() => onShowFiles(e)} sx={REPLY_BUTTON_SX}>Show Files</Button>)}
        </Box>
      )}
    </Box>
  );
}

export default function AssistantChat({ messages, busy, onSend, onAccept, onApplyFix }) {
  const [text, setText] = useState('');
  const [files, setFiles] = useState(null);
  const suggestions = latestSuggestions(messages);
  const send = (body) => {
    const t = (body ?? text).trim();
    if (!t || busy) return;
    setText('');
    onSend(t);
  };
  return (
    <InspectorPane
      width={ASSISTANT_WIDTH}
      headerSx={{ px: '14px', gap: '8px' }}
      header={(
        <>
          <DesignIcon name="sparkle" size={16} color="assistant.mark" />
          <Typography component="h2" sx={{ fontSize: 13, fontWeight: 600, lineHeight: 'normal', flexGrow: 1 }}>Assistant</Typography>
          <Typography sx={{ fontSize: 11, color: 'text.secondary', lineHeight: 'normal' }}>Proposals only, you approve</Typography>
        </>
      )}
      bodySx={{ p: 0, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}
    >
      <Box sx={{ flexGrow: 1, p: '12px 14px', display: 'flex', flexDirection: 'column', gap: '10px', overflowY: 'auto', fontSize: 12, lineHeight: 1.45 }}>
        {messages.map((m) => (m.role === 'user' ? (
          <Box key={m.id} sx={{ alignSelf: 'flex-end', maxWidth: '85%', boxSizing: 'content-box', bgcolor: 'primary.main', color: 'primary.contrastText', p: '8px 11px', borderRadius: '12px 12px 3px 12px' }}>{m.text}</Box>
        ) : (
          <AssistantReply key={m.id} message={m} onAccept={onAccept} onApplyFix={onApplyFix} onShowFiles={setFiles}
            onEdit={(step) => setText(`Change the ${step.name} step: `)} />
        )))}
        {busy && !messages.some((m) => m.streaming) && <Box sx={{ color: 'text.secondary' }}>Thinking…</Box>}
      </Box>
      <Box sx={{ p: '10px 14px 14px', borderTop: 1, borderColor: 'divider', display: 'flex', flexDirection: 'column', gap: '8px', lineHeight: 'normal' }}>
        {suggestions.length > 0 && (
          <Box sx={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
            {suggestions.map((s) => (
              <ButtonBase key={s} onClick={() => send(s)} sx={{ fontSize: 11, p: '3px 8px', borderRadius: '10px', border: 1, borderColor: 'control', bgcolor: 'background.paper', fontFamily: 'inherit', lineHeight: 'normal' }}>{s}</ButtonBase>
            ))}
          </Box>
        )}
        <InputBase
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); send(); } }}
          placeholder="Ask or describe a goal…"
          inputProps={{ 'aria-label': 'Message the assistant' }}
          sx={{
            height: 34, border: 1, borderColor: 'line.frame', borderRadius: '5px', px: '8px', fontSize: 12, bgcolor: 'background.paper',
            '& input': { p: 0 }, '& input::placeholder': { color: 'graph.placeholder', opacity: 1 },
          }}
        />
      </Box>
      <Dialog open={Boolean(files)} onClose={() => setFiles(null)} maxWidth="xs" fullWidth>
        <DialogTitle sx={{ fontSize: 15 }}>{files?.label}</DialogTitle>
        <DialogContent>
          {(files?.files || []).map((f) => <Typography key={f} sx={{ fontSize: 12, fontFamily: MONO_STACK }}>{f}</Typography>)}
        </DialogContent>
        <DialogActions><Button onClick={() => setFiles(null)}>Close</Button></DialogActions>
      </Dialog>
    </InspectorPane>
  );
}
