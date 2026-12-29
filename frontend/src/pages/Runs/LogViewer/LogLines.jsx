// Log lines in a monospaced list on the log paper: line number, local time, a level chip and the message with search
// matches marked (the current match stronger, its row tinted); a warning's row is tinted too.
import { Box, Button, Typography } from '@mui/material';
import { alpha } from '@mui/material/styles';
import { MONO_STACK } from '../../../components/Theme.jsx';
import { utcDate } from '../time';

// Level chips: fill and text by level.
const CHIP = {
  warning: ['home.warnTint', 'graph.noteText'],
  error: ['error.main', 'error.contrastText'],
};
const CHIP_DEFAULT = ['gridline', 'text.secondary'];

const time = (iso) => {
  const d = utcDate(iso);
  if (Number.isNaN(d.getTime())) return '';
  return `${d.toLocaleTimeString([], { hour12: false })}.${String(d.getMilliseconds()).padStart(3, '0')}`;
};

function Highlight({ text, query, current }) {
  if (!query) return text;
  const lower = text.toLowerCase();
  const q = query.toLowerCase();
  const parts = [];
  let at = 0;
  for (let i = lower.indexOf(q); i >= 0; i = lower.indexOf(q, i + q.length)) {
    parts.push(text.slice(at, i));
    parts.push(
      <Box component="mark" key={i} sx={{ bgcolor: current ? 'log.hitCurrent' : 'log.hit', color: 'text.primary', borderRadius: '2px', px: '1px' }}>
        {text.slice(i, i + q.length)}
      </Box>,
    );
    at = i + q.length;
  }
  parts.push(text.slice(at));
  return parts;
}

export default function LogLines({ items, query, matches, currentLine, wrap, hasEarlier, onLoadEarlier, boxRef, showStep, stepName }) {
  // On a phone the message goes on its own line under the time, level and step.
  return (
    <Box
      ref={boxRef}
      sx={{
        flexGrow: 1, minHeight: 0, overflow: 'auto', py: 1, bgcolor: 'log.paper',
        fontFamily: MONO_STACK, fontSize: 12, lineHeight: 1.75,
      }}
    >
      {hasEarlier && (
        <Box sx={{ px: 2, pb: 0.5 }}>
          <Button size="small" onClick={onLoadEarlier}>Load earlier lines</Button>
        </Box>
      )}
      {items.length === 0 && (
        <Typography
          variant="body2"
          sx={{
            color: "text.secondary",
            px: 2,
            py: 1,
            fontFamily: 'inherit'
          }}>No log lines.</Typography>
      )}
      {items.map((l) => {
        const isCurrent = l.line === currentLine;
        const isMatch = matches.has(l.line);
        const [chipBg, chipFg] = CHIP[l.level] || CHIP_DEFAULT;
        return (
          <Box
            key={l.line}
            id={`log-line-${l.line}`}
            sx={{
              display: 'flex', flexWrap: { xs: 'wrap', sm: 'nowrap' }, columnGap: '12px', px: 2, py: { xs: '3px', sm: 0 },
              bgcolor: (t) => (isCurrent ? t.palette.log.currentRow : l.level === 'warning' ? t.palette.log.warnRow
                : l.level === 'error' ? alpha(t.palette.error.main, 0.08) : 'transparent'),
            }}
          >
            <Box component="span" sx={{ minWidth: 30, flex: '0 0 auto', textAlign: 'right', color: 'text.tertiary' }}>{l.line}</Box>
            <Box component="span" sx={{ flex: '0 0 92px', color: 'text.secondary' }}>{time(l.timestamp)}</Box>
            <Box component="span" sx={{ flex: '0 0 52px' }}>
              <Box component="span" sx={{ fontSize: 12, fontWeight: 600, px: '5px', borderRadius: '3px', textTransform: 'uppercase', bgcolor: chipBg, color: chipFg }}>
                {l.level}
              </Box>
            </Box>
            {showStep && (
              <Box component="span" sx={{ flex: '0 0 110px', color: 'text.secondary', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {l.node_id ? stepName(l.node_id) : 'run'}
              </Box>
            )}
            <Box component="span" sx={{ minWidth: 0, flex: { xs: '1 0 100%', sm: '0 1 auto' }, color: 'text.primary', whiteSpace: { xs: 'pre-wrap', sm: wrap ? 'pre-wrap' : 'pre' }, wordBreak: { xs: 'break-word', sm: wrap ? 'break-word' : 'normal' }, overflow: 'hidden', textOverflow: 'ellipsis' }}>
              {isMatch ? <Highlight text={l.message} query={query} current={isCurrent} /> : l.message}
            </Box>
          </Box>
        );
      })}
    </Box>
  );
}
