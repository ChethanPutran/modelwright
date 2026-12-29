// Comment threads on one object (a run, model version, pipeline, dataset, deployment or project): write a comment,
// reply, edit or delete your own (a project admin may change any), resolve or reopen a thread. `@name` mentions notify
// project members. Data from GET/POST/PATCH/DELETE /comments.
import { useState } from 'react';
import { Alert, Box, Button, FormControlLabel, Switch, TextField, Typography } from '@mui/material';
import InitialsAvatar from '../ui/InitialsAvatar';
import { useApiData } from '../../hooks/useApiData';
import { runAction } from '../../utils/plannedAction';
import { formatFeedTime } from '../../utils/format';
import { createComment, deleteComment, listComments, updateComment } from './api';
import Can from '../../components/ui/Can.jsx';
import MentionMenu from './MentionPicker';
import { splitHandles } from './mentions';
import { useMentionable, useMentionPicker } from './useMentions';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined, EditOutlined } from '@mui/icons-material';

function Composer({ placeholder, submitLabel, initial = '', members, onSubmit, onCancel }) {
  const [text, setText] = useState(initial);
  const mention = useMentionPicker({ value: text, setValue: setText, members });
  const [busy, setBusy] = useState(false);
  const send = async () => {
    setBusy(true);
    const ok = await onSubmit(text.trim());
    setBusy(false);
    if (ok) setText('');
  };
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 0.75 }}>
      <Box sx={{ position: 'relative' }}>
        <TextField size="small" multiline maxRows={6} placeholder={placeholder} value={text} fullWidth
          inputRef={mention.bind.inputRef} onChange={mention.bind.onChange} onKeyDown={mention.handleKey}
          slotProps={{
            htmlInput: { 'aria-label': placeholder, maxLength: 4000, onSelect: mention.bind.onSelect }
          }} />
        <MentionMenu {...mention.menu} />
      </Box>
      <Box sx={{ display: 'flex', gap: 1, justifyContent: 'flex-end' }}>
        {onCancel && <Button size="small" onClick={onCancel}>Cancel</Button>}
        <Can action="write" what="comment"><Button size="small" variant="contained" disabled={!text.trim() || busy} onClick={send}>{submitLabel}</Button></Can>
      </Box>
    </Box>
  );
}

// The text with the mentioned members' handles in bold.
function Body({ comment }) {
  if (comment.deleted) return <Typography sx={{ fontSize: 12, fontStyle: 'italic', color: 'text.secondary' }}>This comment was deleted.</Typography>;
  const parts = splitHandles(comment.text);
  return (
    <Typography sx={{ fontSize: 12, whiteSpace: 'pre-wrap', lineHeight: 1.45 }}>
      {parts.map((part, i) => (part.startsWith('@') && comment.mentions.length
        ? <b key={i}>{part}</b> : part))}
    </Typography>
  );
}

function CommentRow({ comment, reply, members, onChanged, onNotice, onReply }) {
  const [editing, setEditing] = useState(false);
  const [replying, setReplying] = useState(false);
  const act = async (action, done) => {
    const outcome = await runAction(action, done);
    if (outcome.severity === 'error') onNotice(outcome.text);
    else onChanged();
    return outcome.severity !== 'error';
  };
  return (
    <Box sx={{ display: 'flex', gap: 1, ml: reply ? 4 : 0 }}>
      <InitialsAvatar name={comment.author?.name} id={comment.author?.user_id} initials={comment.author?.initials} size={24} />
      <Box sx={{ minWidth: 0, flex: 1, display: 'flex', flexDirection: 'column', gap: 0.5 }}>
        <Typography sx={{ fontSize: 12 }}>
          <b>{comment.author?.name || 'Unknown'}</b>{' '}
          <Box component="span" sx={{ color: 'text.secondary' }}>
            {formatFeedTime(comment.created_at)}{comment.edited_at && !comment.deleted ? ' · edited' : ''}{comment.resolved ? ' · resolved' : ''}
          </Box>
        </Typography>
        {editing ? (
          <Composer placeholder="Edit comment" submitLabel="Save" initial={comment.text} members={members} onCancel={() => setEditing(false)}
            onSubmit={async (text) => { const ok = await act(() => updateComment(comment.id, { text })); if (ok) setEditing(false); return false; }} />
        ) : <Body comment={comment} />}
        {!editing && !comment.deleted && (
          <Box sx={{ display: 'flex', gap: 1.5, '& .MuiButton-root': { minWidth: 0, p: 0, fontSize: 12 } }}>
            {!reply && <Button size="small" onClick={() => setReplying((r) => !r)}>Reply</Button>}
            {!reply && (
              <Can action="write" what="resolve comments"><Button size="small" onClick={() => act(() => updateComment(comment.id, { resolved: !comment.resolved }))}>
                {comment.resolved ? 'Reopen' : 'Resolve'}
              </Button></Can>
            )}
            {comment.can_edit && <Can action="write" what="edit comments"><ActionButton icon={EditOutlined} label="Edit" onClick={() => setEditing(true)}/></Can>}
            {comment.can_edit && <Can action="write" what="delete comments"><ActionButton icon={DeleteOutlineOutlined} label="Delete" color="error" onClick={() => act(() => deleteComment(comment.id))}/></Can>}
          </Box>
        )}
        {replying && (
          <Composer placeholder="Reply…" submitLabel="Reply" members={members} onCancel={() => setReplying(false)}
            onSubmit={async (text) => { const ok = await onReply(comment.id, text); if (ok) setReplying(false); return false; }} />
        )}
      </Box>
    </Box>
  );
}

export default function CommentsPanel({ target }) {
  const [showResolved, setShowResolved] = useState(false);
  const [notice, setNotice] = useState(null);
  const members = useMentionable();
  const key = `comments:${target.kind}:${target.id}`;
  const comments = useApiData(() => listComments(target), key);
  const items = comments.data?.items || [];
  const visible = [];
  items.forEach((c) => {
    if (!c.parent_id) visible.push({ top: c, replies: [] });
    else visible[visible.length - 1]?.replies.push(c);
  });
  const shown = visible.filter((t) => showResolved || !t.top.resolved);
  const hidden = visible.length - shown.length;

  const post = async (text, parentId = null) => {
    const outcome = await runAction(() => createComment(target, text, parentId));
    if (outcome.severity === 'error') { setNotice(outcome.text); return false; }
    setNotice(null);
    comments.reload();
    return true;
  };
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5 }}>
      {(notice || comments.error) && <Alert severity="error" onClose={() => setNotice(null)}>{notice || comments.error}</Alert>}
      <Composer placeholder="Write a comment… type @ to mention a member" submitLabel="Comment" members={members} onSubmit={(text) => post(text)} />
      {!comments.loading && !shown.length && (
        <Typography variant="body2" sx={{
          color: "text.secondary"
        }}>{hidden ? 'All threads are resolved.' : 'No comments yet.'}</Typography>
      )}
      {shown.map(({ top, replies }) => (
        <Box key={top.id} sx={{ display: 'flex', flexDirection: 'column', gap: 1, p: 1, border: 1, borderColor: 'divider', borderRadius: '8px', opacity: top.resolved ? 0.7 : 1 }}>
          <CommentRow comment={top} members={members} onChanged={comments.reload} onNotice={setNotice} onReply={post} />
          {replies.map((r) => <CommentRow key={r.id} comment={r} reply members={members} onChanged={comments.reload} onNotice={setNotice} onReply={post} />)}
        </Box>
      ))}
      {visible.some((t) => t.top.resolved) && (
        <FormControlLabel control={<Switch size="small" checked={showResolved} onChange={(e) => setShowResolved(e.target.checked)} />}
          label={<Typography sx={{ fontSize: 12 }}>Show resolved</Typography>} />
      )}
    </Box>
  );
}
