// A list of checks, each with a status (good, review / warning, failed, ...), a title, how it was checked and a short
// result on the right: dataset quality checks, reproducibility checks. look="line" puts each check on one line, as
// siblings of the caller's column (its gap spaces them).
import { Box, Typography } from '@mui/material';
import { TONE_COLOR } from './status';

const TONE = {
  good: 'success', review: 'warning', warning: 'warning', failed: 'error', error: 'error',
  computing: 'info', skipped: 'neutral',
};
const MARK = { success: '●', warning: '▲', error: '✕', info: '◌', neutral: '–' };

/** The designs' check rows (look="design"): 10 px apart, each over a light rule, 12 px text at 1.4 line height.
 * look="rows" is the same row without the rule and with a regular title, as siblings of the caller's column. */
function DesignList({ items, onOpen, plain = false }) {
  const rows = items.map((item) => {
    const tone = TONE[item.status] || 'neutral';
    return (
      <Box key={item.id} sx={{ display: 'flex', gap: '10px', alignItems: 'flex-start', fontSize: 12, lineHeight: 1.4, ...(!plain && { pb: '6px', borderBottom: 1, borderColor: 'gridline' }) }}>
        <Box component="span" aria-hidden sx={{ color: TONE_COLOR[tone], width: 14, flexShrink: 0 }}>{MARK[tone]}</Box>
        <Box sx={{ display: 'flex', flexDirection: 'column', flexGrow: 1, minWidth: 0 }}>
          <Box component="span" sx={{ fontWeight: plain ? 400 : 600 }}>{item.title}</Box>
          {item.detail && <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>{item.detail}</Box>}
        </Box>
        <Box component="span" sx={{ color: TONE_COLOR[tone], whiteSpace: 'nowrap' }}>{item.result}</Box>
        {item.action && onOpen && (
          <Box component="button" type="button" onClick={() => onOpen(item)}
               sx={{ font: 'inherit', fontSize: 12, color: 'primary.dark', background: 'none', border: 0, cursor: 'pointer', p: 0 }}>
            {item.action}
          </Box>
        )}
      </Box>
    );
  });
  return plain ? rows : <Box sx={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>{rows}</Box>;
}

/** The one-line check rows of the Datasets design (look="line"): a bold ✓, ! or × and the result, with the action
 * after a dot ("14 near-duplicates · Review"), 10 px apart. */
const LINE_MARK = { success: '✓', warning: '!', error: '×', info: '◌', neutral: '–' };
function LineList({ items, onOpen }) {
  return (
    <>
      {items.map((item) => {
        const tone = TONE[item.status] || 'neutral';
        return (
          <Box key={item.id} sx={{ display: 'flex', gap: '8px', fontSize: 12, lineHeight: 'normal' }}>
            <Box component="span" aria-hidden sx={{ color: TONE_COLOR[tone], fontWeight: 700 }}>{LINE_MARK[tone]}</Box>
            <span>{item.action && onOpen ? `${item.title} ·` : item.title}</span>
            {item.action && onOpen && (
              <Box component="button" type="button" onClick={() => onOpen(item)}
                   sx={{ font: 'inherit', color: 'primary.dark', background: 'none', border: 0, cursor: 'pointer', p: 0 }}>
                {item.action}
              </Box>
            )}
          </Box>
        );
      })}
    </>
  );
}

export default function CheckList({ items, onOpen, look }) {
  if (look === 'design') return <DesignList items={items} onOpen={onOpen} />;
  if (look === 'line') return <LineList items={items} onOpen={onOpen} />;
  if (look === 'rows') return <DesignList items={items} onOpen={onOpen} plain />;
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column' }}>
      {items.map((item) => {
        const tone = TONE[item.status] || 'neutral';
        return (
          <Box
            key={item.id}
            sx={{ display: 'flex', gap: 1.25, alignItems: 'flex-start', py: 0.75, borderBottom: 1, borderColor: 'divider', '&:last-of-type': { borderBottom: 0 } }}
          >
            <Box component="span" aria-hidden sx={{ color: TONE_COLOR[tone], width: 14, fontSize: 12, lineHeight: 1.6 }}>{MARK[tone]}</Box>
            <Box sx={{ flexGrow: 1, minWidth: 0 }}>
              <Typography sx={{ fontSize: 12, fontWeight: 600 }}>{item.title}</Typography>
              {item.detail && <Typography variant="caption" component="div" sx={{
                color: "text.secondary"
              }}>{item.detail}</Typography>}
            </Box>
            <Typography sx={{ fontSize: 12, color: TONE_COLOR[tone], whiteSpace: 'nowrap' }}>{item.result}</Typography>
            {item.action && onOpen && (
              <Typography
                component="button"
                type="button"
                onClick={() => onOpen(item)}
                sx={{ fontSize: 12, color: 'primary.main', background: 'none', border: 0, cursor: 'pointer', p: 0 }}
              >
                {item.action}
              </Typography>
            )}
          </Box>
        );
      })}
    </Box>
  );
}
