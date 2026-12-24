// A compact source list of filters (categories, folders, ...) with a count on the right of each row.
// `items`: [{id, label, count, group?}]; the selected row uses the accent colour. Rows that follow each other with the
// same `group` sit under one small heading.
import { Box, ListItemButton, Typography } from '@mui/material';

function Row({ it, value, onChange }) {
  return (
    <ListItemButton
      selected={value === it.id}
      onClick={() => onChange(it.id)}
      sx={{ height: 28, px: 1.25, borderRadius: '6px', mb: '1px', '&.Mui-selected, &.Mui-selected:hover': { bgcolor: 'primary.main', color: 'primary.contrastText' } }}
    >
      <Typography noWrap sx={{ fontSize: 13, flex: 1 }}>{it.label}</Typography>
      {it.count != null && <Typography sx={{ fontSize: 11, opacity: 0.75 }}>{it.count}</Typography>}
    </ListItemButton>
  );
}

export default function CountedList({ items, value, onChange, sx }) {
  // Consecutive rows with the same `group` share one framed box under the group's heading; rows without a group stand alone.
  const blocks = [];
  items.forEach((it) => {
    const last = blocks[blocks.length - 1];
    if (it.group && last?.group === it.group) last.items.push(it);
    else blocks.push({ group: it.group, items: [it] });
  });
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', ...sx }}>
      {blocks.map((b, i) => (b.group ? (
        <Box key={`${b.group}-${i}`} role="group" aria-label={b.group}
             sx={{ border: 1, borderColor: 'divider', borderRadius: '8px', p: '4px', mb: '8px', bgcolor: 'background.paper' }}>
          <Typography sx={{ fontSize: 11, fontWeight: 600, color: 'text.secondary', px: 0.75, pt: '2px', pb: '4px' }}>{b.group}</Typography>
          {b.items.map((it) => <Row key={it.id} it={it} value={value} onChange={onChange} />)}
        </Box>
      ) : b.items.map((it) => <Row key={it.id} it={it} value={value} onChange={onChange} />)))}
    </Box>
  );
}
