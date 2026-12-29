// A list pane of links (the design's "Workspace settings" column): one 30 px row per screen, the current one tinted,
// and optional rows under a divider. Under `md` the rows are one strip that scrolls sideways. Rows are navigation, so they come from navigation data, not from the API.
import { Box } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import ListPane from './ListPane';

const Row = ({ item, active, muted }) => (
  <Box
    component={RouterLink}
    to={item.path}
    aria-current={active ? 'page' : undefined}
    sx={{
      display: 'flex', alignItems: 'center', height: 30, px: '10px', borderRadius: '6px', fontSize: 13, lineHeight: 'normal',
      textDecoration: 'none', color: active ? 'info.main' : muted ? 'text.secondary' : 'text.primary',
      bgcolor: active ? 'background.listSelected' : 'transparent',
      whiteSpace: 'nowrap', flexShrink: 0, '@media (pointer: coarse)': { height: 40 },
      '&:hover': { bgcolor: active ? 'background.listSelected' : 'action.hover' },
    }}
  >
    {item.label}
  </Box>
);

// The designs' nav column is 200 px (the shell adds its 1 px border).
export default function LinkListPane({ title, items, moreItems = [], activeId, width = 200 }) {
  return (
    <ListPane title={title} width={width}>
      <Box component="nav" aria-label={title} sx={{ display: 'flex', flexDirection: { xs: 'row', md: 'column' }, overflowX: { xs: 'auto', md: 'visible' }, gap: '2px' }}>
        {items.map((item) => <Row key={item.id} item={item} active={item.id === activeId} />)}
        {moreItems.length > 0 && <Box sx={{ height: { md: '1px' }, width: { xs: '1px', md: 'auto' }, flexShrink: 0, bgcolor: 'divider', my: 1, mx: 0.5 }} />}
        {moreItems.map((item) => <Row key={item.id} item={item} active={item.id === activeId} muted />)}
      </Box>
    </ListPane>
  );
}
