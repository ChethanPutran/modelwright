// A comment thread: the first comment and its replies (initials avatar, author, time, text) and a reply box.
// `messages`: [{id, author: {name}, text, created_at}]; `onReply(text)` returns a promise (the box clears on success).
import { useState } from 'react';
import { Box, Button, TextField, Typography } from '@mui/material';
import InitialsAvatar from './InitialsAvatar';
import { formatTime } from '../../utils/format';
import Can from '../../components/ui/Can.jsx';

export default function CommentThread({ messages, onReply, replyPlaceholder = 'Reply…', footer }) {
  const [text, setText] = useState('');
  const [sending, setSending] = useState(false);
  const send = () => {
    if (!text.trim() || !onReply) return;
    setSending(true);
    Promise.resolve(onReply(text.trim()))
      .then((ok) => ok !== false && setText(''))
      .finally(() => setSending(false));
  };
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.25 }}>
      {messages.map((m) => (
        <Box key={m.id} sx={{ display: 'flex', gap: 1 }}>
          <InitialsAvatar name={m.author?.name} id={m.author?.id} size={24} />
          <Box sx={{ minWidth: 0 }}>
            <Typography sx={{ fontSize: 12 }}>
              <b>{m.author?.name || 'Unknown'}</b>{' '}
              <Box component="span" sx={{ color: 'text.secondary' }}>{formatTime(m.created_at)}</Box>
            </Typography>
            <Typography sx={{ fontSize: 12, whiteSpace: 'pre-wrap' }}>{m.text}</Typography>
          </Box>
        </Box>
      ))}
      {onReply && (
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: 0.75 }}>
          <TextField size="small" multiline maxRows={4} placeholder={replyPlaceholder} value={text} onChange={(e) => setText(e.target.value)} />
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
            <Box sx={{ flex: 1, minWidth: 0 }}>{footer}</Box>
            <Can action="write" what="reply to comments"><Button size="small" variant="contained" disabled={!text.trim() || sending} onClick={send}>Reply</Button></Can>
          </Box>
        </Box>
      )}
    </Box>
  );
}
