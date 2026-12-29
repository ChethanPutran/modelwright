// Component palette (d10 §4): categories and components come from GET /model-studio/components; the package's own
// reusable blocks are listed under "My blocks". Drag a row onto the canvas or double-click it to add it.
import { useMemo, useState } from 'react';
import { Box, InputBase, Tooltip, Typography } from '@mui/material';
import { DRAG_TYPE } from '../constants.js';
import { DesignIcon, tapToAdd } from '../../../components/ui';

const SEARCH = { display: 'flex', alignItems: 'center', gap: '6px', height: 26, px: 1, bgcolor: 'background.track', borderRadius: '6px', mb: 1, flexShrink: 0 };
const HEADER = { fontSize: 12, fontWeight: 600, color: 'text.secondary', p: '10px 8px 2px' };
const ROW = {
  display: 'flex', alignItems: 'center', gap: 1, height: 26, minHeight: 26, px: 1, borderRadius: '6px', fontSize: 12, cursor: 'grab',
  '&:hover': { bgcolor: 'action.hover' },
};

const GROUP_HEADER = {
  display: 'flex', alignItems: 'center', gap: '6px', fontSize: 12, fontWeight: 700, color: 'text.primary', textTransform: 'uppercase',
  letterSpacing: 0.4, p: '8px 6px 4px', cursor: 'pointer', userSelect: 'none', background: 'none', border: 0, width: '100%', textAlign: 'left',
};

const Palette = ({ catalog, onAdd, onAddPort }) => {
  const [query, setQuery] = useState('');
  // Groups the user folded; a search opens them all, so a match is never hidden.
  const [folded, setFolded] = useState(() => new Set());
  const toggleGroup = (name) => setFolded((prev) => {
    const next = new Set(prev);
    if (next.has(name)) next.delete(name); else next.add(name);
    return next;
  });

  const grouped = useMemo(() => {
    const q = query.trim().toLowerCase();
    const match = (c) =>
      !q || c.label.toLowerCase().includes(q) || c.summary.toLowerCase().includes(q) || c.id.toLowerCase().includes(q);
    const categories = catalog.categories
      .map((cat) => ({ ...cat, items: catalog.components.filter((c) => c.category === cat.id && match(c)) }))
      .filter((cat) => cat.items.length > 0);
    // The backend names the groups (their order and each category's group); the package's own blocks come last.
    const names = [...new Set([...(catalog.groups || []), 'Other']), 'My blocks'];
    const groupOf = (cat) => (cat.id === 'subgraph' ? 'My blocks' : cat.group || 'Other');
    return names
      .map((name) => ({ name, categories: categories.filter((cat) => groupOf(cat) === name) }))
      .filter((g) => g.categories.length > 0);
  }, [catalog, query]);
  const searching = Boolean(query.trim());
  const ports = !query.trim() || 'input output'.includes(query.trim().toLowerCase());

  return (
    <Box sx={{ height: '100%', display: 'flex', flexDirection: 'column', gap: '1px', p: '10px 8px', boxSizing: 'border-box', minHeight: 0 }}>
      <Box component="label" sx={{ ...SEARCH, color: 'text.secondary' }}>
        <DesignIcon name="searchComponents" size={12} strokeWidth={2} />
        <InputBase
          placeholder="Components"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          inputProps={{ 'aria-label': 'Search components' }}
          sx={{ flex: 1, fontSize: 12, '& input': { p: 0 } }}
        />
      </Box>
      <Box sx={{ overflowY: 'auto', flex: 1, display: 'flex', flexDirection: 'column', gap: '1px', mx: '-8px', px: '8px' }}>
        {grouped.map((group) => {
          const open = searching || !folded.has(group.name);
          const count = group.categories.reduce((n, cat) => n + cat.items.length, 0);
          return (
            <Box key={group.name} role="group" aria-label={group.name}
                 sx={{ border: 1, borderColor: 'divider', borderRadius: '8px', bgcolor: 'background.paper', p: '0 4px 4px', mb: '8px', display: 'flex', flexDirection: 'column', gap: '1px' }}>
              <Box component="button" type="button" aria-expanded={open} onClick={() => toggleGroup(group.name)} sx={GROUP_HEADER}>
                <Box component="span" aria-hidden sx={{ width: 10, fontSize: 12 }}>{open ? '▾' : '▸'}</Box>
                {group.name}
                <Box component="span" sx={{ fontWeight: 400, color: 'text.secondary', ml: 'auto' }}>{count}</Box>
              </Box>
              {open && group.categories.map((cat) => (
                <Box key={cat.id} sx={{ display: 'contents' }}>
                  {(group.categories.length > 1 || cat.label !== group.name) && cat.id !== 'subgraph' && (
                    <Typography sx={{ ...HEADER, pt: '6px' }}>{cat.label}</Typography>
                  )}
                  {cat.items.map((c) => (
                    <Tooltip key={c.id} title={c.available === false && c.disabled_note ? `${c.summary} (${c.disabled_note})` : c.summary} placement="right" enterDelay={600}>
                      <Box
                        draggable
                        onDragStart={(e) => {
                          e.dataTransfer.setData(DRAG_TYPE, c.id);
                          e.dataTransfer.effectAllowed = 'move';
                        }}
                        {...tapToAdd(() => onAdd(c.id))}
                        sx={{ ...ROW, color: c.subgraph ? 'info.main' : 'text.primary', opacity: c.available === false ? 0.5 : 1 }}
                      >
                        <DesignIcon name={c.ui?.icon} size={14} color={c.subgraph ? 'info.main' : 'text.secondary'} />
                        <Box component="span" title={c.label} sx={{ minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{c.label}</Box>
                      </Box>
                    </Tooltip>
                  ))}
                </Box>
              ))}
            </Box>
          );
        })}
        {ports && (
          <>
            <Typography sx={HEADER}>Graph</Typography>
            <Box sx={{ ...ROW, cursor: 'pointer' }} role="button" {...tapToAdd(() => onAddPort('$in'))} title="Double-click to add a graph input"><DesignIcon name="sources" size={14} color="text.secondary" />Input</Box>
            <Box sx={{ ...ROW, cursor: 'pointer' }} role="button" {...tapToAdd(() => onAddPort('$out'))} title="Double-click to add a graph output"><DesignIcon name="upload" size={14} color="text.secondary" />Output</Box>
          </>
        )}
        {grouped.length === 0 && !ports && (
          <Typography sx={{ p: 1, fontSize: 12, color: 'text.secondary' }}>No component matches “{query}”.</Typography>
        )}
      </Box>
    </Box>
  );
};

export default Palette;
