// The automations of the project in the list pane: an enable switch, the name and the backend's status line.
import { useState } from 'react';
import { Box, Button, ButtonBase, Menu, MenuItem, Typography } from '@mui/material';
import ListPane from '../../components/ui/ListPane';
import Can from '../../components/ui/Can.jsx';

// AutomationSummary.status → mark and colour of its status line (presentation only).
const STATUS_LOOK = {
  ok: ['✓', 'success.main'],
  failed: ['✕', 'error.main'],
  fired: ['▲', 'warning.main'],
  paused: ['–', 'text.secondary'],
  never_run: ['·', 'text.secondary'],
};

// The design's small switch: a 28 × 16 track with a 12 px knob.
function Toggle({ on, label, onChange }) {
  return (
    <ButtonBase
      role="switch"
      aria-checked={on}
      aria-label={label}
      onClick={(e) => { e.stopPropagation(); onChange(!on); }}
      sx={{
        width: 28, height: 16, flex: '0 0 28px', borderRadius: '8px', mt: '2px', position: 'relative',
        bgcolor: on ? 'switchOn' : 'control',
      }}
    >
      <Box component="span" sx={{ position: 'absolute', left: on ? 14 : 2, top: 2, width: 12, height: 12, borderRadius: '50%', bgcolor: 'common.white' }} />
    </ButtonBase>
  );
}

export default function AutomationList({ automations, selectedId, onSelect, onToggle, onNew, templates = [], onTemplate }) {
  const [anchor, setAnchor] = useState(null);
  return (
    <ListPane
      title="Automations"
      width={290}
      actions={(
        <Can action="write" what="create an automation">
          <Button variant="outlined" disabled={!onNew} onClick={onNew} sx={{ minHeight: 24, height: 24, fontSize: 12, px: 1.5, whiteSpace: 'nowrap', flexShrink: 0 }}>+ New</Button>
        </Can>
      )}
    >
      <Menu anchorEl={anchor} open={Boolean(anchor)} onClose={() => setAnchor(null)}>
        {templates.map((t) => (
          <MenuItem key={t.id} onClick={() => { setAnchor(null); onTemplate(t); }} sx={{ display: 'block', maxWidth: 360, whiteSpace: 'normal' }}>
            <Typography sx={{ fontSize: 13, fontWeight: 600 }}>{t.name}</Typography>
            <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{t.description}</Typography>
          </MenuItem>
        ))}
      </Menu>
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
        {templates.length > 0 && (
          <Can action="write" what="create an automation">
            <Button variant="outlined" onClick={(e) => setAnchor(e.currentTarget)} aria-haspopup="menu" sx={{ minHeight: 26, height: 26, fontSize: 12, mb: '6px', whiteSpace: 'nowrap', justifyContent: 'space-between' }}>
              <span>From template</span><span aria-hidden="true">▾</span>
            </Button>
          </Can>
        )}
        {automations.length === 0 && (
          <Typography
            variant="body2"
            sx={{
              color: "text.secondary",
              px: 1,
              py: 1
            }}>No automations yet.{templates.length > 0 && ' Start from a template, or add one with + New.'}</Typography>
        )}
        {automations.map((a) => {
          const selected = a.id === selectedId;
          const [mark, color] = STATUS_LOOK[a.status] || STATUS_LOOK.never_run;
          return (
            <ButtonBase
              key={a.id}
              component="div"
              onClick={() => onSelect(a.id)}
              aria-current={selected ? 'true' : undefined}
              sx={{
                width: '100%', display: 'flex', justifyContent: 'flex-start', alignItems: 'flex-start', gap: '10px', p: '9px 10px', borderRadius: '8px',
                textAlign: 'left', bgcolor: selected ? 'primary.fill' : 'transparent', color: selected ? 'primary.contrastText' : 'text.primary',
                '&:hover': { bgcolor: selected ? 'primary.fill' : 'action.hover' },
              }}
            >
              <Toggle on={a.enabled} label={`${a.enabled ? 'Pause' : 'Enable'} ${a.name}`} onChange={(v) => onToggle(a, v)} />
              <Box sx={{ minWidth: 0, display: 'flex', flexDirection: 'column', gap: '2px', fontSize: 12 }}>
                <Typography sx={{ fontSize: 12, fontWeight: 600, lineHeight: 1.35, color: 'inherit' }}>{a.name}</Typography>
                <Typography sx={{ fontSize: 12, lineHeight: 'normal', color: selected ? 'inherit' : color }}>{`${mark} ${a.status_text}`}</Typography>
              </Box>
            </ButtonBase>
          );
        })}
      </Box>
    </ListPane>
  );
}
