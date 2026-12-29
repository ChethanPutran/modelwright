// What a screen shows when it has nothing yet (EmptyStates design): a picture or an icon tile, a title, a line of help,
// buttons ({ label, primary, onClick }) and an optional `hint` command ("Or from the command line: mw run …").
// `variant="page"` fills the screen's content, centred; `variant="card"` is the dashed card of the "Other empty states"
// band (smaller type and buttons). The text comes from the caller (the backend's empty-state copy, d21).
import { Box, Button } from '@mui/material';
import { MONO_STACK } from '../Theme';
import DesignIcon from './DesignIcon';

const PAGE = {
  root: { flexGrow: 1, gap: '14px', p: '40px 20px 20px' },
  title: { fontSize: 22, fontWeight: 700 },
  text: { fontSize: 13, lineHeight: 1.5, maxWidth: 420 },
  buttons: { gap: '10px' },
  button: {},
};
const CARD = {
  root: { justifyContent: 'flex-start', gap: '6px', p: '16px', border: '1px dashed', borderColor: 'line.frame', borderRadius: '10px', bgcolor: 'background.paper', minWidth: 0 },
  title: { fontSize: 13, fontWeight: 600 },
  text: { fontSize: 12, lineHeight: 1.45 },
  buttons: { gap: '8px' },
  button: { height: 26, minHeight: 26, fontSize: 12 },
};

export default function EmptyState({ variant = 'page', art, icon, title, description, actions = [], hint, sx }) {
  const v = variant === 'card' ? CARD : PAGE;
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', textAlign: 'center', lineHeight: 'normal', ...v.root, ...sx }}>
      {art || (icon && (
        <Box component="span" sx={{ width: 40, height: 40, borderRadius: '10px', bgcolor: 'background.tint', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <DesignIcon name={icon} size={20} color="primary.main" />
        </Box>
      ))}
      <Box component="span" sx={v.title}>{title}</Box>
      {description && <Box component="span" sx={{ color: 'text.secondary', ...v.text }}>{description}</Box>}
      {actions.length > 0 && (
        <Box sx={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'center', pt: '4px', ...v.buttons }}>
          {actions.map((a) => (
            <Button key={a.label} variant={a.primary ? 'contained' : 'outlined'} onClick={a.onClick} sx={v.button}>{a.label}</Button>
          ))}
        </Box>
      )}
      {hint && (
        <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>
          Or from the command line:{' '}
          <Box component="code" sx={{ fontFamily: MONO_STACK, fontSize: 12, lineHeight: 1.55, bgcolor: 'background.note', p: '1px 5px', borderRadius: '4px' }}>{hint}</Box>
        </Box>
      )}
    </Box>
  );
}
