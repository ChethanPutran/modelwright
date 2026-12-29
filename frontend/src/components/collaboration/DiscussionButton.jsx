// A "Comments" button for a screen's toolbar that opens a side drawer with the object's comments and note.
import { useState } from 'react';
import { Box, Button, Drawer, IconButton, Tab, Tabs, Typography } from '@mui/material';
import CommentsPanel from './CommentsPanel';
import NotePanel from './NotePanel';

export default function DiscussionButton({ target, label }) {
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState('comments');
  if (!target?.id) return null;
  return (
    <>
      <Button variant="outlined" onClick={() => setOpen(true)}>Comments &amp; Notes</Button>
      <Drawer anchor="right" open={open} onClose={() => setOpen(false)} slotProps={{
        paper: { sx: { width: 380, maxWidth: '100vw', p: 2, gap: 1.5, display: 'flex', flexDirection: 'column' } }
      }}>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
          <Typography sx={{ fontSize: 14, fontWeight: 700, flex: 1, minWidth: 0 }} noWrap>{label || 'Comments & notes'}</Typography>
          <IconButton size="small" aria-label="Close" onClick={() => setOpen(false)}>✕</IconButton>
        </Box>
        <Tabs value={tab} onChange={(_, v) => setTab(v)} aria-label="Comments and notes">
          <Tab value="comments" label="Comments" />
          <Tab value="notes" label="Notes" />
        </Tabs>
        <Box sx={{ overflowY: 'auto', flex: 1 }}>
          {tab === 'comments' ? <CommentsPanel target={target} /> : <NotePanel target={target} />}
        </Box>
      </Drawer>
    </>
  );
}
