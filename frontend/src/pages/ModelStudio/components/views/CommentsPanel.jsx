// Co-editing (d21 "CoEditing"): the studio's Comments and History tabs. Comment threads are pinned to nodes (the pin
// numbers show on the canvas); History lists the revisions. Data: GET/POST/PATCH /model-graphs/{id}/comments (+ replies)
// and GET .../revisions. GET .../live is served as a snapshot with only the caller present (no live room yet, ISS-0121).
import { useState } from 'react';
import { Alert, Box, Button, InputBase } from '@mui/material';
import { useTheme } from '@mui/material/styles';
import InitialsAvatar from '../../../../components/ui/InitialsAvatar';
import { MONO_STACK } from '../../../../components/Theme';
import { formatTime } from '../../../../utils/format';
import { errorText } from './viewUtils.js';
import { addComment, deleteComment, editComment, getRevisions, listComments, replyComment, resolveComment } from '../../api.js';
import { useLoad } from './viewUtils.js';
import MentionMenu from '../../../../components/collaboration/MentionPicker';
import { useMentionable, useMentionPicker } from '../../../../components/collaboration/useMentions';
import Can from '../../../../components/ui/Can.jsx';

const LAB = { fontSize: 12, color: 'text.secondary', lineHeight: 'normal' };
const SEC = { fontSize: 12, fontWeight: 600, color: 'text.secondary', lineHeight: 'normal' };
const LINK = { all: 'unset', position: 'relative', cursor: 'pointer', fontSize: 12, color: 'text.secondary', '&:hover': { textDecoration: 'underline' } };
const clock = (iso) => (iso ? new Date(iso).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' }) : '');

/** A thread's number on a pin (rounded except the bottom-left corner, like a speech bubble). */
export function ThreadPin({ thread, size = 20, sx }) {
  const theme = useTheme();
  const colours = theme.palette.graph.presence;
  return (
    <Box
      component="span"
      sx={{
        width: size, height: size, flex: `0 0 ${size}px`, borderRadius: `${size / 2}px ${size / 2}px ${size / 2}px 2px`,
        bgcolor: colours[(thread.pin_color ?? 0) % colours.length], color: 'common.white', fontSize: size >= 20 ? 10 : 9, fontWeight: 700,
        display: 'flex', alignItems: 'center', justifyContent: 'center', lineHeight: 'normal', ...sx,
      }}
    >
      {thread.number ?? '•'}
    </Box>
  );
}

/** A participant's avatar in their presence colour (`sx` adds styles, e.g. the toolbar stack's ring). */
export function Avatar({ person, size = 22, fontSize = 9, sx }) {
  const theme = useTheme();
  const colours = theme.palette.graph.presence;
  return (
    <InitialsAvatar
      name={person?.name}
      id={person?.id}
      size={size}
      fontSize={fontSize}
      initials={person?.initials}
      color={person?.color != null ? colours[person.color % colours.length] : null}
      sx={sx}
    />
  );
}

export default function CommentsPanel({ graphId, definition, selection, onSelect, view = 'comments', comments }) {
  const [openId, setOpenId] = useState(null);
  const [draft, setDraft] = useState('');
  const [reply, setReply] = useState('');
  const [showResolved, setShowResolved] = useState(false);
  const [notice, setNotice] = useState(null);
  const [editing, setEditing] = useState(null); // { id, text } while a message is being edited
  const members = useMentionable();
  const draftMention = useMentionPicker({ value: draft, setValue: setDraft, members });
  const replyMention = useMentionPicker({ value: reply, setValue: setReply, members });
  const editMention = useMentionPicker({
    value: editing?.text ?? '', setValue: (text) => setEditing((e) => (e ? { ...e, text } : e)), members,
  });
  const revisions = useLoad(() => getRevisions(graphId), view === 'history' ? graphId : null);

  const data = comments.data;
  const list = (data?.threads || []).filter((c) => showResolved || !c.resolved);
  const nodeOf = (uid) => definition?.nodes?.find((x) => x.uid === uid || x.id === uid);
  // The open thread: the one picked, else the one on the selected node, else the latest.
  const current = list.find((c) => c.id === openId) || list.find((c) => nodeOf(c.node_uid)?.id === selection) || list[0];
  const others = list.filter((c) => c !== current);
  const node = definition?.nodes?.find((n) => n.id === selection);

  /** Run a write. Resolves to true on success. */
  const write = (call, apply) =>
    call()
      .then((r) => {
        setNotice(null);
        apply(r);
        return true;
      })
      .catch((err) => {
        setNotice({ severity: 'error', text: errorText(err) });
        return false;
      });
  const replace = (c) => comments.setData({ ...data, threads: data.threads.map((x) => (x.id === c.id ? c : x)) });
  const send = () => {
    const text = reply.trim();
    if (!text || !current) return;
    if (current) {
      write(() => replyComment(graphId, current.id, text), (r) => { replace({ ...current, replies: [...(current.replies || []), r] }); setReply(''); });
    }
  };

  /** Save an edit or delete a message, then reload the threads (the server owns numbers, labels and who may edit). */
  const change = (call) =>
    write(call, () => listComments(graphId).then((fresh) => { comments.setData(fresh); setEditing(null); }));
  const saveEdit = () => {
    const text = editing?.text.trim();
    if (text) change(() => editComment(editing.id, text));
  };

  if (view === 'history') {
    return (
      <Box sx={{ p: '12px 14px', display: 'flex', flexDirection: 'column', gap: '6px', fontSize: 12, lineHeight: 'normal' }}>
        {revisions.error && <Alert severity="error">{revisions.error}</Alert>}
        {(Array.isArray(revisions.data) ? revisions.data : []).map((r, i, all) => (
          <Box key={r.hash} sx={{ borderBottom: 1, borderColor: 'graph.softLine', pb: '6px', display: 'flex', flexDirection: 'column', gap: '2px' }}>
            <span><b>{`rev ${r.number ?? all.length - i}`}</b>{r.author?.name ? ` · ${r.author.name}` : ''}</span>
            <Box component="span" sx={LAB}>{formatTime(r.created_at)}</Box>
            <Box component="span" sx={{ ...LAB, fontFamily: MONO_STACK }}>{`${String(r.hash).slice(0, 19)}…`}</Box>
          </Box>
        ))}
      </Box>
    );
  }

  return (
    <Box sx={{ p: '12px 14px', display: 'flex', flexDirection: 'column', gap: '12px', overflow: 'hidden', lineHeight: 'normal' }}>
      {notice && <Alert severity={notice.severity}>{notice.text}</Alert>}
      {comments.error && <Alert severity="error">{comments.error}</Alert>}
      {current && (
        <>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <ThreadPin thread={current} />
            <Box component="span" sx={{ fontSize: 13, fontWeight: 600, flexGrow: 1 }}>{`On "${current.node_label}"`}</Box>
            <Can action="write" what="resolve comments"><Button
              variant="outlined"
              onClick={() => write(() => resolveComment(graphId, current.id, !current.resolved), replace)}
              sx={{ minHeight: 24, height: 24, fontSize: 12, px: '8px' }}
            >
              {current.resolved ? 'Reopen' : '✓ Resolve'}
            </Button></Can>
          </Box>
          <Box sx={{ display: 'flex', flexDirection: 'column', gap: '10px', p: '10px 12px', bgcolor: 'background.paper', border: 1, borderColor: 'divider', borderRadius: '10px' }}>
            {[current, ...(current.replies || [])].map((m) => (
              <Box key={m.id} sx={{ display: 'flex', gap: '8px', fontSize: 12, lineHeight: 1.45 }}>
                <Avatar person={m.author} />
                <Box sx={{ display: 'flex', flexDirection: 'column', gap: '2px', minWidth: 0 }}>
                  <span><b>{m.author?.name || 'Unknown'}</b> <Box component="span" sx={{ ...LAB, lineHeight: 'inherit' }}>{clock(m.created_at)}</Box></span>
                  {editing?.id === m.id ? (
                    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
                      <Box sx={{ position: 'relative' }}>
                        <InputBase
                          multiline fullWidth autoFocus value={editing.text}
                          inputRef={editMention.bind.inputRef} onChange={editMention.bind.onChange} onKeyDown={editMention.handleKey}
                          inputProps={{ 'aria-label': 'Edit comment', onSelect: editMention.bind.onSelect }}
                          sx={{ border: 1, borderColor: 'graph.field', borderRadius: '5px', px: '8px', py: '4px', fontSize: 12, bgcolor: 'background.paper' }}
                        />
                        <MentionMenu {...editMention.menu} />
                      </Box>
                      <Box sx={{ display: 'flex', gap: '6px' }}>
                        <Button variant="contained" onClick={saveEdit} disabled={!editing.text.trim()} sx={{ minHeight: 22, height: 22, fontSize: 12, px: '10px' }}>Save</Button>
                        <Button variant="outlined" onClick={() => setEditing(null)} sx={{ minHeight: 22, height: 22, fontSize: 12, px: '10px' }}>Cancel</Button>
                      </Box>
                    </Box>
                  ) : (
                    <Box component="span" sx={{ whiteSpace: 'pre-wrap' }}>{m.text}{m.edited_at ? <Box component="span" sx={{ ...LAB, lineHeight: 'inherit' }}>{' (edited)'}</Box> : null}</Box>
                  )}
                  {m.can_edit && editing?.id !== m.id && (
                    <Box sx={{ display: 'flex', gap: '10px' }}>
                      <Box component="button" type="button" onClick={() => setEditing({ id: m.id, text: m.text })} sx={LINK}>Edit</Box>
                      <Box component="button" type="button" onClick={() => change(() => deleteComment(m.id))} sx={LINK}>Delete</Box>
                    </Box>
                  )}
                </Box>
              </Box>
            ))}
            <Box sx={{ display: 'flex', flexDirection: 'column', gap: '6px', borderTop: 1, borderColor: 'graph.softLine', pt: '10px' }}>
              <Box sx={{ position: 'relative' }}>
                <InputBase
                  fullWidth value={reply}
                  inputRef={replyMention.bind.inputRef}
                  onChange={replyMention.bind.onChange}
                  onKeyDown={(e) => {
                    if (replyMention.handleKey(e)) return;
                    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
                  }}
                  placeholder="Reply, @ to mention…"
                  inputProps={{ 'aria-label': 'Reply', onSelect: replyMention.bind.onSelect }}
                  sx={{
                    height: 32, border: 1, borderColor: 'graph.field', borderRadius: '5px', px: '8px', fontSize: 12, bgcolor: 'background.paper',
                    '& input': { p: 0 }, '& input::placeholder': { color: 'graph.placeholder', opacity: 1 },
                  }}
                />
                <MentionMenu {...replyMention.menu} />
              </Box>
              <Box sx={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
                <Box component="span" sx={{ ...LAB, flexGrow: 1 }}>{`Pinned to node id ${current.node_uid}, follows it when moved`}</Box>
                <Can action="write" what="reply to comments"><Button variant="contained" onClick={send} sx={{ minHeight: 24, height: 24, fontSize: 12, px: '14px' }}>Reply</Button></Can>
              </Box>
            </Box>
          </Box>
        </>
      )}
      {!comments.loading && !list.length && <Box component="span" sx={LAB}>No open threads.</Box>}

      {others.length > 0 && (
        <>
          <Box component="span" sx={SEC}>Other threads</Box>
          {others.map((c) => (
            <Box
              key={c.id}
              onClick={() => { setOpenId(c.id); const n = nodeOf(c.node_uid); if (n) onSelect(n.id); }}
              sx={{
                display: 'flex', gap: '8px', alignItems: 'flex-start', fontSize: 12, lineHeight: 1.4, p: '8px 10px', border: 1, borderColor: 'divider',
                borderRadius: '8px', bgcolor: 'background.paper', cursor: 'pointer', opacity: c.resolved ? 0.6 : 1,
              }}
            >
              <ThreadPin thread={c} size={18} />
              <Box sx={{ display: 'flex', flexDirection: 'column', minWidth: 0 }}>
                <span><b>{c.node_label}</b>{' · '}{c.author?.name}</span>
                <Box component="span" sx={{ color: 'text.secondary' }}>{c.text}</Box>
                <Box component="span" sx={{ ...LAB, lineHeight: 'inherit' }}>
                  {`${(c.replies || []).length ? `${(c.replies || []).length} ${(c.replies || []).length === 1 ? 'reply' : 'replies'}` : 'No replies'} · ${c.resolved ? 'resolved' : 'open'}`}
                </Box>
              </Box>
            </Box>
          ))}
        </>
      )}

      <Box
        component="label"
        sx={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: 12, cursor: 'pointer' }}
      >
        <Box component="span" sx={{ width: 30, height: 18, borderRadius: '9px', bgcolor: showResolved ? 'primary.main' : 'graph.control', position: 'relative' }}>
          <Box component="span" sx={{ position: 'absolute', left: showResolved ? 14 : 2, top: 2, width: 14, height: 14, borderRadius: '50%', bgcolor: 'background.paper' }} />
          <Box component="input" type="checkbox" checked={showResolved} onChange={(e) => setShowResolved(e.target.checked)} sx={{ position: 'absolute', opacity: 0, inset: 0, m: 0 }} />
        </Box>
        {`Show resolved (${data?.resolved_count ?? 0})`}
      </Box>

      {node && !list.some((c) => nodeOf(c.node_uid)?.id === selection) && (
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
          <Box component="span" sx={SEC}>{`New thread on "${node.id}"`}</Box>
          <Box sx={{ position: 'relative' }}>
            <InputBase
              fullWidth value={draft}
              inputRef={draftMention.bind.inputRef} onChange={draftMention.bind.onChange} onKeyDown={draftMention.handleKey}
              placeholder="Comment, @ to mention…"
              inputProps={{ 'aria-label': 'New comment', onSelect: draftMention.bind.onSelect }}
              sx={{ height: 30, border: 1, borderColor: 'graph.field', borderRadius: '5px', px: '8px', fontSize: 12, bgcolor: 'background.paper', '& input': { p: 0 } }}
            />
            <MentionMenu {...draftMention.menu} />
          </Box>
          <Box>
            <Can action="write" what="comment"><Button
              variant="contained"
              disabled={!draft.trim()}
              sx={{ minHeight: 24, height: 24, fontSize: 12 }}
              onClick={() => write(() => addComment(graphId, { node_uid: node.uid || node.id, text: draft.trim() }), (c) => { comments.setData({ ...data, threads: [c, ...(data?.threads || [])], open_count: (data?.open_count ?? 0) + 1 }); setOpenId(c.id); setDraft(''); })}
            >
              Comment
            </Button></Can>
          </Box>
        </Box>
      )}

      <Box sx={{ p: '9px 11px', borderRadius: '8px', bgcolor: 'graph.selectedTint', color: 'info.main', fontSize: 12, lineHeight: 1.45 }}>
        Every change is checked by the server before it is saved. If two people edit the same setting, the later edit wins and both people are told.
      </Box>
    </Box>
  );
}
