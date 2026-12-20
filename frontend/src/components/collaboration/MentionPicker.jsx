// The member list that opens under a comment box while an @mention is being typed (hooks: useMentions.js).
import { Box, Paper, Typography } from '@mui/material';
import InitialsAvatar from '../ui/InitialsAvatar';

export default function MentionMenu({ options, selected, open, onPick }) {
  if (!open) return null;
  return (
    <Paper elevation={4} role="listbox" aria-label="Mention a member"
      sx={{ position: 'absolute', zIndex: 10, left: 0, right: 0, top: '100%', mt: 0.5, maxHeight: 220, overflowY: 'auto' }}>
      {options.map((m, i) => (
        <Box key={m.user_id} role="option" aria-selected={i === selected}
          onMouseDown={(e) => { e.preventDefault(); onPick(m); }}
          sx={{ display: 'flex', alignItems: 'center', gap: 1, px: 1, py: 0.5, cursor: 'pointer',
            bgcolor: i === selected ? 'action.selected' : 'transparent', '&:hover': { bgcolor: 'action.hover' } }}>
          <InitialsAvatar name={m.name} id={m.user_id} size={20} />
          <Typography sx={{ fontSize: 12, flex: 1 }}>{m.name}</Typography>
          <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>{`@${m.handle} · ${m.role}`}</Typography>
        </Box>
      ))}
    </Paper>
  );
}
