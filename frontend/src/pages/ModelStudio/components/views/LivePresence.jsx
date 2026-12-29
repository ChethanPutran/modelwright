// Live co-editing (d21 "CoEditing"): who is in the graph's live room, their cursors and the nodes they are on, and the
// latest change by someone else. Data: GET /model-graphs/{id}/live, the room snapshot (the socket's first message).
import { useState } from 'react';
import { ViewportPortal } from '@xyflow/react';
import { Box, Link } from '@mui/material';
import { useTheme } from '@mui/material/styles';
import { Avatar } from './CommentsPanel.jsx';
import { presenceColour } from './livePresence.js';

const LAB = { fontSize: 12, color: 'text.secondary', lineHeight: 'normal' };

/** The toolbar's presence: overlapping avatars, "Live · N editing" and the sync state. */
export function LiveStatus({ room }) {
  const theme = useTheme();
  const people = room?.participants || [];
  if (!people.length) return null;
  return (
    <>
      <Box sx={{ display: 'flex', alignItems: 'center', pl: '6px' }} title={people.map((p) => (p.you ? `${p.user.name} (you)` : p.user.name)).join(', ')}>
        {people.map((p) => (
          <Avatar
            key={p.user.id}
            person={p.user}
            size={26}
            fontSize={10}
            sx={{ boxSizing: 'border-box', border: 2, borderColor: 'background.paper', ml: '-6px', boxShadow: `0 0 0 1.5px ${presenceColour(theme, p.user)}` }}
          />
        ))}
      </Box>
      <Box component="span" sx={{ fontSize: 12, color: 'success.main', whiteSpace: 'nowrap', lineHeight: 'normal' }}>
        <Box component="span" sx={{ display: 'inline-block', width: 7, height: 7, borderRadius: '50%', mr: '5px', verticalAlign: '1px', bgcolor: 'success.main' }} />
        {`Live · ${people.length} editing`}
      </Box>
      <Box component="span" sx={{ ...LAB, whiteSpace: 'nowrap' }}>
        {[room.synced ? 'Synced' : 'Syncing…', room.validated_by_server ? 'validated by server' : null].filter(Boolean).join(', ')}
      </Box>
    </>
  );
}

/** Co-editors' pointers, in graph coordinates (they move with the canvas). Render inside <ReactFlow>. */
export function LiveCursors({ room }) {
  const theme = useTheme();
  const others = (room?.participants || []).filter((p) => !p.you && p.cursor);
  return (
    <ViewportPortal>
      {others.map((p) => {
        const colour = presenceColour(theme, p.user);
        return (
          <Box key={p.user.id} sx={{ position: 'absolute', left: 0, top: 0, transform: `translate(${p.cursor.x}px, ${p.cursor.y}px)`, pointerEvents: 'none', zIndex: 10 }}>
            <svg width="16" height="18" viewBox="0 0 16 18" aria-hidden="true">
              <path d="M1 1l13 7-6 1.5L5 16z" fill={colour} stroke={theme.palette.background.paper} strokeWidth="1.5" />
            </svg>
            <Box
              component="span"
              sx={{ position: 'absolute', left: 14, top: 14, whiteSpace: 'nowrap', fontSize: 12, fontWeight: 600, color: 'common.white', bgcolor: colour, p: '2px 7px', borderRadius: '5px', lineHeight: 'normal' }}
            >
              {p.user.name}
            </Box>
          </Box>
        );
      })}
    </ViewportPortal>
  );
}

/** The latest change by someone else, with Follow, and the undo note; on the canvas's bottom corners. */
export function LiveNotices({ room, onFollow }) {
  const [dismissed, setDismissed] = useState(null);
  const change = room?.recent_changes?.[0];
  const show = change && dismissed !== change;
  return (
    <>
      {show && (
        <Box
          sx={{
            position: 'absolute', left: 16, bottom: 14, zIndex: 5, display: 'flex', alignItems: 'center', gap: '10px', p: '8px 12px',
            bgcolor: 'background.paper', border: 1, borderColor: 'divider', borderRadius: '8px', boxShadow: '0 4px 14px rgba(0,0,0,0.10)',
            fontSize: 12, lineHeight: 'normal',
          }}
        >
          <Avatar person={change.author} size={18} />
          <span>
            {`${change.author.name} changed `}
            {change.setting && <b>{change.setting}</b>}
            {change.before != null && change.after != null ? ` ${change.before} → ${change.after}` : ''}
            {` in ${change.node_label}`}
          </span>
          {/* The toast appears as the change arrives. */}
          <Box component="span" sx={LAB}>· now</Box>
          <Link component="button" underline="none" onClick={() => { setDismissed(change); onFollow?.(change.author); }} sx={{ fontSize: 12, color: 'primary.dark' }}>
            {`Follow ${change.author.name}`}
          </Link>
        </Box>
      )}
      {room?.participants?.length > 1 && (
        <Box
          sx={{
            position: 'absolute', right: 16, bottom: 14, zIndex: 5, p: '7px 11px', bgcolor: 'background.paper', border: 1,
            borderColor: 'divider', borderRadius: '8px', fontSize: 12, color: 'text.secondary', lineHeight: 'normal',
          }}
        >
          ⌘Z undoes only your own changes
        </Box>
      )}
    </>
  );
}
