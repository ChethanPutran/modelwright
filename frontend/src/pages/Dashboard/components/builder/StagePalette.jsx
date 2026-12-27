// The builder's stage palette (Workspace design): a search field and the stage groups the backend lists
// (GET /pipelines/stages `palette`), each row its stage's icon in the colour of its group and the stage's short name. Picking a row
// opens the stage's form in the inspector; planned rows say so.
import { useState } from 'react';
import { Box, InputBase, Tooltip } from '@mui/material';
import { DesignIcon } from '../../../../components/ui';
import { STAGE_PALETTE } from '../../../../constants/pipelineStages';

export const PALETTE_WIDTH = 190;

// Icon colour of each palette group (presentation only).
const GROUP_COLOR = { data: 'switchOn', model: 'home.iconPurple', ship: 'home.iconOrange' };

const ROW_SX = {
  display: 'flex', alignItems: 'center', gap: '8px', height: 28, px: '8px', borderRadius: '6px', fontSize: 12,
  cursor: 'pointer', '&:hover': { bgcolor: 'action.hover' }, '&:focus-visible': { outline: 2, outlineColor: 'primary.main' },
};

export default function StagePalette({ onPick, onPlanned }) {
  const [query, setQuery] = useState('');
  const q = query.trim().toLowerCase();
  const groups = STAGE_PALETTE
    .map((g) => ({ ...g, items: g.items.filter((i) => !q || i.label.toLowerCase().includes(q)) }))
    .filter((g) => g.items.length);
  return (
    <Box component="nav" aria-label="Stages" sx={{
      flex: `0 0 ${PALETTE_WIDTH}px`, borderRight: 1, borderColor: 'divider', bgcolor: 'background.inspector', p: '10px 8px',
      boxSizing: 'border-box', display: 'flex', flexDirection: 'column', gap: '1px', overflowY: 'auto', lineHeight: 'normal',
    }}
    >
      <Box component="label" sx={{
        display: 'flex', alignItems: 'center', gap: '6px', height: 26, flexShrink: 0, px: '8px', bgcolor: 'background.track',
        borderRadius: '6px', fontSize: 12, color: 'text.secondary', mb: '8px',
      }}
      >
        <DesignIcon name="search" size={12} strokeWidth={2} color="text.secondary" />
        <InputBase value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Stages"
          inputProps={{ 'aria-label': 'Search stages' }}
          sx={{ flexGrow: 1, fontSize: 12, '& input': { p: 0, height: 'auto' }, '& input::placeholder': { color: 'text.secondary', opacity: 1 } }} />
      </Box>
      {groups.map((g, gi) => (
        <Box key={g.id} role="group" aria-label={g.label} sx={{ display: 'contents' }}>
          <Box sx={{ fontSize: 11, fontWeight: 600, color: 'text.secondary', p: gi === 0 ? '6px 8px 2px' : '10px 8px 2px' }}>{g.label}</Box>
          {g.items.map((item) => {
            const row = (
              <Box key={item.label} role="button" tabIndex={0} sx={ROW_SX}
                onClick={() => (item.stage ? onPick(item.stage) : onPlanned(item))}
                onKeyDown={(e) => { if (e.key === 'Enter') (item.stage ? onPick(item.stage) : onPlanned(item)); }}
              >
                <DesignIcon name={item.icon} size={14} color={GROUP_COLOR[g.id] || 'text.tertiary'} />
                {item.label}
              </Box>
            );
            return item.stage ? row : <Tooltip key={item.label} title={item.note || ''} placement="right">{row}</Tooltip>;
          })}
        </Box>
      ))}
    </Box>
  );
}
