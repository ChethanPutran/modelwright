// The data steps you can add to a pipeline, grouped by category (from GET /data-pipelines/steps). Drag a step onto the
// canvas or double-click it to add it. Steps the backend lists as disabled are shown greyed with their note. A step
// for some kinds of rows shows them; with a step selected, steps for other kinds than its rows are dimmed.
import { useMemo, useState } from 'react';
import { Box, InputBase, Tooltip, Typography } from '@mui/material';
import { DesignIcon, tapToAdd } from '../../components/ui';
import { categoryColor } from './categories';
import { fits } from './modalities.js';

export const STEP_DRAG_TYPE = 'application/x-data-step';
export const PALETTE_WIDTH = 200;

const ROW = {
  display: 'flex', alignItems: 'center', gap: '8px', minHeight: 28, px: 1, borderRadius: '6px', fontSize: 12, '&:hover': { bgcolor: 'action.hover' },
};

const capitalise = (s) => s.charAt(0).toUpperCase() + s.slice(1);

export default function StepPalette({ specs, onAdd, disabled, given, givenBy }) {
  const [query, setQuery] = useState('');
  const grouped = useMemo(() => {
    const q = query.trim().toLowerCase();
    const groups = new Map();
    specs.filter((s) => !q || s.name.toLowerCase().includes(q) || s.description.toLowerCase().includes(q)).forEach((s) => {
      groups.set(s.category, [...(groups.get(s.category) || []), s]);
    });
    return [...groups.entries()];
  }, [specs, query]);

  return (
    <Box aria-label="Step palette" sx={{ width: PALETTE_WIDTH, flexShrink: 0, display: 'flex', flexDirection: 'column', p: '10px 8px', boxSizing: 'border-box', borderRight: 1, borderColor: 'divider', minHeight: 0 }}>
      <Box component="label" sx={{ display: 'flex', alignItems: 'center', gap: '6px', height: 26, px: 1, bgcolor: 'background.track', borderRadius: '6px', mb: 1, color: 'text.secondary' }}>
        <DesignIcon name="searchComponents" size={12} strokeWidth={2} />
        <InputBase placeholder="Steps" value={query} onChange={(e) => setQuery(e.target.value)} inputProps={{ 'aria-label': 'Search steps' }} sx={{ flex: 1, fontSize: 12, '& input': { p: 0 } }} />
      </Box>
      <Box sx={{ overflowY: 'auto', flex: 1, display: 'flex', flexDirection: 'column', gap: '1px' }}>
        {grouped.map(([category, items], i) => (
          <Box key={category} sx={{ display: 'contents' }}>
            <Typography sx={{ fontSize: 12, fontWeight: 600, color: 'text.secondary', p: `${i === 0 ? 4 : 10}px 8px 2px` }}>{capitalise(category)}</Typography>
            {items.map((s) => {
              const off = s.disabled || disabled;
              const kinds = s.modalities || [];
              const misfit = s.category !== 'source' && !fits(s, given);
              const tip = misfit ? `${s.description} It works on ${kinds.join(' or ')} rows; ${givenBy} gives ${given.join(' or ')} rows.` : s.description;
              return (
                <Tooltip key={s.id} title={tip} placement="right" enterDelay={500}>
                  <Box
                    draggable={!off}
                    aria-disabled={off}
                    onDragStart={(e) => { e.dataTransfer.setData(STEP_DRAG_TYPE, s.id); e.dataTransfer.effectAllowed = 'move'; }}
                    {...tapToAdd(() => !off && onAdd(s.id))}
                    sx={{ ...ROW, cursor: off ? 'not-allowed' : 'grab', opacity: off || misfit ? 0.5 : 1 }}
                  >
                    <DesignIcon name={s.icon} size={14} color={categoryColor(s.category)} />
                    <Box component="span" title={s.name} sx={{ flex: 1, minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{s.name}</Box>
                    {kinds.length > 0 && <Box component="span" sx={{ fontSize: 12, color: 'text.secondary', flexShrink: 0 }}>{kinds.join(' · ')}</Box>}
                  </Box>
                </Tooltip>
              );
            })}
          </Box>
        ))}
        {grouped.length === 0 && <Typography sx={{ p: 1, fontSize: 12, color: 'text.secondary' }}>{specs.length ? `No step matches “${query}”.` : 'Loading steps…'}</Typography>}
      </Box>
    </Box>
  );
}
