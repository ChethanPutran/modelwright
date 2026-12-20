// The automations of the project in the list pane: an enable switch, the name and the backend's status line.
import { Box, Button, ButtonBase, Typography } from '@mui/material';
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

export default function AutomationList({ automations, selectedId, onSelect, onToggle, onNew }) {
  return (
    <ListPane
      title="Automations"
      width={290}
      actions={<Can action="write" what="create an automation"><Button variant="outlined" onClick={onNew} sx={{ minHeight: 24, height: 24, fontSize: 12, px: 1.5 }}>+ New</Button></Can>}
    >
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
        {automations.length === 0 && (
          <Typography variant="body2" color="text.secondary" sx={{ px: 1, py: 1 }}>No automations yet.</Typography>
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
                textAlign: 'left', bgcolor: selected ? 'primary.main' : 'transparent', color: selected ? 'primary.contrastText' : 'text.primary',
                '&:hover': { bgcolor: selected ? 'primary.main' : 'action.hover' },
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
