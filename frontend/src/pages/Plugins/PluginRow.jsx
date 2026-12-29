// One plugin of a list: its name and what it is for, which open its info, and its control (a switch or a button) beside it.
import { Box, ButtonBase, Typography } from '@mui/material';
import InitialsAvatar from '../../components/ui/InitialsAvatar';

export default function PluginRow({ id, label, description, muted = false, onOpen, control, children }) {
  return (
    <Box component="li" sx={{ display: 'flex', flexDirection: 'column', gap: '6px', py: '10px', borderTop: 1, borderColor: 'divider', '&:first-of-type': { borderTop: 0 } }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
        <ButtonBase
          onClick={onOpen} aria-label={`About ${label}`}
          sx={{ flexGrow: 1, minWidth: 0, justifyContent: 'flex-start', textAlign: 'left', gap: '12px', borderRadius: '8px', p: '4px', m: '-4px', opacity: muted ? 0.75 : 1,
            '&:hover': { bgcolor: 'action.hover' }, '&:focus-visible': { outline: 2, outlineColor: 'primary.main' } }}
        >
          <InitialsAvatar name={label} id={id} size={32} fontSize={12} variant="rounded" muted={muted} />
          <Box component="span" sx={{ minWidth: 0 }}>
            <Typography component="span" sx={{ display: 'block', fontSize: 13, fontWeight: 600 }}>{label}</Typography>
            <Typography component="span" sx={{ fontSize: 12, color: 'text.secondary', overflow: 'hidden', display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical' }}>
              {description}
            </Typography>
          </Box>
        </ButtonBase>
        {control}
      </Box>
      {children}
    </Box>
  );
}
