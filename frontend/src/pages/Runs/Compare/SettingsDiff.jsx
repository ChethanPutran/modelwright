// The Compare design's settings table: a grey head row, one row per setting with each run's value. Read like a code diff:
// the first (reference) run's value of a row that differs is tinted red, the other runs' values green, and the part of
// the text that changed is marked stronger. rows: [{ key, label, differs, values: [string] }], values in column order.
import { Box } from '@mui/material';
import { CLAMP } from '../../../components/ui/clampText';
import { scrollRowsSx } from '../../../components/ui/tableStyles';
import { changedSegments } from './settingsDiff';

const TINT = {
  removed: { bg: 'run.diffRemoved', strong: 'run.diffRemovedStrong' },
  added: { bg: 'run.diffAdded', strong: 'run.diffAddedStrong' },
};

function Value({ text, other, tone }) {
  if (!tone) return text;
  return changedSegments(text, other).map((p, i) => (
    p.changed ? <Box component="span" key={i} sx={{ bgcolor: TINT[tone].strong, borderRadius: '2px' }}>{p.text}</Box> : p.text
  ));
}

export default function SettingsDiff({ title, columns, rows }) {
  const grid = { display: 'grid', gridTemplateColumns: `minmax(0, 1.6fr) repeat(${columns.length}, minmax(0, 1fr))`, p: '8px 16px', lineHeight: 'normal', columnGap: '8px' };
  return (
    <Box role="table" aria-label="Settings" sx={{ border: 1, borderColor: 'divider', borderRadius: '10px', ...scrollRowsSx(180 + 130 * columns.length) }}>
      <Box role="row" sx={{ ...grid, fontSize: 12, fontWeight: 600, color: 'text.secondary', bgcolor: 'background.subtle', borderBottom: 1, borderColor: 'divider' }}>
        <Box component="span" role="columnheader" sx={CLAMP}>{title}</Box>
        {columns.map((c) => <Box component="span" role="columnheader" key={c.key} title={String(c.label)} sx={CLAMP}>{c.label}</Box>)}
      </Box>
      {rows.map((r) => (
        <Box role="row" key={r.key} sx={{ ...grid, fontSize: 12, borderBottom: 1, borderColor: 'background.rowLine', alignItems: 'start' }}>
          <Box component="span" role="rowheader" title={String(r.label)} sx={{ color: 'home.textStrong', ...CLAMP }}>{r.label}</Box>
          {r.values.map((v, i) => {
            const tone = r.differs ? (i === 0 ? 'removed' : v !== r.values[0] ? 'added' : null) : null;
            return (
              <Box component="span" role="cell" key={columns[i].key} title={String(v)}
                   sx={tone ? { ...CLAMP, bgcolor: TINT[tone].bg, px: '6px', borderRadius: '4px' } : CLAMP}>
                {/* One child, so the line clamp counts lines of text rather than boxes. */}
                <span><Value text={String(v)} other={String((tone === 'removed' ? r.values.find((x) => x !== r.values[0]) : r.values[0]) ?? '')} tone={tone} /></span>
              </Box>
            );
          })}
        </Box>
      ))}
    </Box>
  );
}
