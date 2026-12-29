// A selectable row card (radio): title, optional tag, a description line and a right-hand note.
import { Box, ButtonBase, Typography } from '@mui/material';
import { PILL_TINTS } from './pillTints';

export default function ChoiceCard({ title, tag, tagColor = 'default', description, note, selected, disabled, onSelect }) {
  return (
    <ButtonBase
      role="radio"
      aria-checked={selected}
      disabled={disabled}
      onClick={onSelect}
      sx={{
        width: '100%', display: 'flex', gap: '12px', alignItems: 'center', textAlign: 'left', p: '10px 12px',
        borderRadius: '10px', border: selected ? 2 : 1, borderColor: selected ? 'primary.main' : 'divider', lineHeight: 'normal',
        bgcolor: selected ? 'home.choiceTint' : 'background.paper', opacity: disabled ? 0.55 : 1, font: 'inherit',
      }}
    >
      <Box aria-hidden sx={{ width: 16, height: 16, flex: '0 0 16px', borderRadius: '50%', boxSizing: 'border-box', border: selected ? 5 : 1.5, borderColor: selected ? 'primary.main' : 'home.faint' }} />
      <Box sx={{ flexGrow: 1, minWidth: 0, display: 'flex', flexDirection: 'column', gap: '1px' }}>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <Typography sx={{ fontSize: 13, fontWeight: 600, lineHeight: 'normal' }}>{title}</Typography>
          {tag && (
            <Box component="span" sx={{
              fontSize: 12, px: '6px', py: '1px', borderRadius: '4px', lineHeight: 'normal',
              bgcolor: tagColor === 'success' ? PILL_TINTS.success[0] : 'gridline', color: tagColor === 'success' ? 'success.main' : 'text.secondary',
            }}
            >
              {tag}
            </Box>
          )}
        </Box>
        {description && <Typography variant="caption" component="div" sx={{ lineHeight: 'normal' }}>{description}</Typography>}
      </Box>
      {note && <Typography variant="caption" sx={{ whiteSpace: 'nowrap', textAlign: 'right', lineHeight: 'normal' }}>{note}</Typography>}
    </ButtonBase>
  );
}
