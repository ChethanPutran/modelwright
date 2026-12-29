// The markdown note of one object, shown as text with an Edit button; saved with PUT /notes/{kind}/{id}. A save from a
// stale revision is refused (409) and the editor says so instead of overwriting a newer note.
import { useState } from 'react';
import { Alert, Box, Button, TextField, Typography } from '@mui/material';
import { useApiData } from '../../hooks/useApiData';
import { runAction } from '../../utils/plannedAction';
import { formatFeedTime } from '../../utils/format';
import { getNote, putNote } from './api';
import Can from '../../components/ui/Can.jsx';

export default function NotePanel({ target, emptyText = 'No notes yet.', readOnly = false }) {
  const key = `note:${target.kind}:${target.id}`;
  const note = useApiData(() => getNote(target), key);
  const [draft, setDraft] = useState(null);
  const [notice, setNotice] = useState(null);
  const [busy, setBusy] = useState(false);
  const n = note.data;

  const save = async () => {
    setBusy(true);
    const outcome = await runAction(() => putNote(target, draft, n.revision));
    setBusy(false);
    if (outcome.severity === 'error') { setNotice(outcome.text); return; }
    setNotice(null);
    setDraft(null);
    note.reload();
  };
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
      {(notice || note.error) && <Alert severity="error" onClose={() => setNotice(null)}>{notice || note.error}</Alert>}
      {draft === null ? (
        <>
          <Typography variant="body2" color={n?.markdown ? 'text.primary' : 'text.secondary'} sx={{ whiteSpace: 'pre-wrap' }}>
            {n?.markdown || emptyText}
          </Typography>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
            {!readOnly && <Can action="write" what="edit notes"><Button size="small" variant="outlined" disabled={!n} onClick={() => setDraft(n.markdown)}>{n?.markdown ? 'Edit' : 'Write a note'}</Button></Can>}
            {n?.updated_at && (
              <Typography variant="caption">{`Saved ${formatFeedTime(n.updated_at)}${n.updated_by ? ` by ${n.updated_by.name}` : ''}`}</Typography>
            )}
          </Box>
        </>
      ) : (
        <>
          <TextField multiline minRows={6} maxRows={20} value={draft} onChange={(e) => setDraft(e.target.value)}
            placeholder="Markdown" slotProps={{
            htmlInput: { 'aria-label': 'Note', maxLength: 20000 }
          }} />
          <Box sx={{ display: 'flex', gap: 1 }}>
            <Can action="write" what="edit notes"><Button size="small" variant="contained" disabled={busy} onClick={save}>Save note</Button></Can>
            <Button size="small" onClick={() => { setDraft(null); setNotice(null); }}>Cancel</Button>
          </Box>
        </>
      )}
    </Box>
  );
}
