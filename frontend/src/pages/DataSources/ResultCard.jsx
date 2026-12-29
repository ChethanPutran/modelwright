// One hub search result: id, description, downloads, size, licence, how well it fits the project, and its action.
import { Box, Button } from '@mui/material';
import { MONO_STACK } from '../../components/Theme';
import { formatBytes } from '../../utils/format';

const LEVEL_COLOR = { good: 'success.main', warning: 'warning.main', neutral: 'text.secondary' };
const LEVEL_MARK = { good: '●', warning: '▲', neutral: '●' };
const small = { height: 24, fontSize: 12, minHeight: 24, minWidth: 0, fontWeight: 400 };

const compact = (n) => (n == null ? '—' : n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n));

export default function ResultCard({ item, selected, onSelect, onImport, onOpen }) {
  return (
    <Box
      onClick={onSelect}
      sx={{
        border: selected ? 2 : 1, borderColor: selected ? 'primary.main' : 'divider', borderRadius: '10px',
        p: '12px 14px', display: 'flex', flexDirection: 'column', gap: '6px', cursor: 'pointer', minWidth: 0,
      }}
    >
      <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
        <Box component="span" title={item.ref} sx={{ fontFamily: MONO_STACK, fontSize: 12, lineHeight: 1.55, fontWeight: 600, flexGrow: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          {item.ref}
        </Box>
      </Box>
      <Box component="span" sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 1.4 }}>{item.description}</Box>
      <Box sx={{ display: 'flex', gap: '12px', fontSize: 12, color: 'text.secondary' }}>
        <span>↓ {compact(item.downloads)}</span>
        <span>{formatBytes(item.size_bytes, 'GB')}</span>
        {item.license && <span>{item.license}</span>}
      </Box>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
        <Box component="span" sx={{ fontSize: 12, color: LEVEL_COLOR[item.assessment.level] }}>
          {`${LEVEL_MARK[item.assessment.level]} ${item.assessment.text}`}
        </Box>
        <Box sx={{ flexGrow: 1 }} />
        {item.imported ? (
          <Button variant="outlined" sx={small} onClick={(e) => { e.stopPropagation(); onOpen(item.imported); }}>Open</Button>
        ) : (
          <Button variant={selected ? 'contained' : 'outlined'} sx={{ ...small, fontWeight: selected ? 600 : 400 }} onClick={(e) => { e.stopPropagation(); onImport(item); }}>Import…</Button>
        )}
      </Box>
    </Box>
  );
}
