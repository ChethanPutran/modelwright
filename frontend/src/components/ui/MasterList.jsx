// The list of a list-and-detail screen (models, deployments, batch jobs), shown in the window's list pane: a title
// with actions, then one row per item with a primary line and a secondary line (often a status). Selection is the
// caller's. `note` is a small grey paragraph right after the rows (e.g. targets coming soon). `wrapPrimary` lets a long
// primary line wrap (as the batch jobs list does) instead of ending in an ellipsis. `width` and `footerSx` go to the
// ListPane; a `footer` that is not text (a button) is placed as it is. `inline` puts the secondary text on the same
// line, at the right ("fundus … Images · v3"). `more` ({ onMore, busy }) adds a Load more button, which also fires when it
// scrolls into view, for a list that is fetched a page at a time.
import { List, ListItemButton, Typography } from '@mui/material';
import ListPane from './ListPane';
import LoadMore from './LoadMore';

export default function MasterList({
  title, subtitle, actions, items, selectedId, onSelect, empty, footer, loading, note, wrapPrimary = false, width, footerSx, inline = false, more = null,
}) {
  const foot = typeof footer === 'string' ? <Typography component="div" variant="caption">{footer}</Typography> : footer;
  return (
    <ListPane title={title} subtitle={subtitle} actions={actions} footer={foot} footerSx={footerSx} width={width}>
      <List dense disablePadding aria-label={title}>
        {!loading && items.length === 0 && (
          <Typography
            variant="body2"
            sx={{
              color: "text.secondary",
              px: 1,
              py: 2
            }}>{empty}</Typography>
        )}
        {items.map((item) => (
          <ListItemButton
            key={item.id}
            selected={item.id === selectedId}
            onClick={() => onSelect(item.id)}
            sx={{
              flexDirection: inline ? 'row' : 'column', alignItems: inline ? 'center' : 'flex-start', gap: inline ? '10px' : '2px',
              borderRadius: '7px', py: inline ? '8px' : '9px', px: 1.5, mb: '2px',
              '&.Mui-selected, &.Mui-selected:hover': { bgcolor: 'primary.fill', color: 'primary.contrastText' },
              '&.Mui-selected .MuiTypography-root, &.Mui-selected [role=status]': { color: 'inherit' },
            }}
          >
            <Typography sx={{ fontSize: 12, fontWeight: 600, lineHeight: 'normal', flexGrow: inline ? 1 : 0 }} noWrap={!wrapPrimary}>{item.primary}</Typography>
            {item.secondary && (
              <Typography component="div" sx={{ fontSize: 12, lineHeight: 'normal', color: 'text.secondary' }} noWrap>{item.secondary}</Typography>
            )}
          </ListItemButton>
        ))}
      </List>
      {more && <LoadMore onMore={more.onMore} busy={more.busy} />}
      {note && (
        <Typography component="div" sx={{ px: 1.5, py: 1, fontSize: 12, lineHeight: 1.5, color: 'text.secondary' }}>{note}</Typography>
      )}
    </ListPane>
  );
}
