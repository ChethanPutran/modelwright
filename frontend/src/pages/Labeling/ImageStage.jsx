// The item being labelled on a dark stage, with its file name, size and metadata, the drawing tools and the boxes
// already drawn. A table row (no width or height) is shown as its column values on the page's own background.
import { Box } from '@mui/material';
import ApiImage from '../../components/ui/ApiImage';

const TOOL_NAMES = { box: 'Box tool' };

const Tag = ({ children }) => (
  <Box component="span" sx={{ p: '3px 8px', borderRadius: '5px', bgcolor: 'rgba(255,255,255,0.14)', color: '#FFFFFF', fontSize: 12 }}>{children}</Box>
);

export default function ImageStage({ item, tools = [], toolKeys = {} }) {
  const boxes = (item?.annotations || []).flatMap((a) => a.boxes.map((b) => ({ ...b, who: a.user_name })));
  const drawing = tools.filter((t) => TOOL_NAMES[t]);
  const sized = Boolean(item?.width && item?.height);
  const size = sized ? [`${item.width.toLocaleString()} × ${item.height.toLocaleString()}`] : [];
  return (
    <Box sx={{ position: 'relative', bgcolor: item && !sized ? 'background.default' : '#1C1C1E', minHeight: { xs: 'min(470px, 60dvh)', md: 470 }, flexGrow: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', overflow: 'hidden' }}>
      {item && !sized && (
        <Box component="dl" sx={{ m: 0, p: 2, maxWidth: '80%', display: 'grid', gridTemplateColumns: 'auto 1fr', gap: '6px 16px', color: 'text.primary', fontSize: 14 }}>
          {Object.entries(item.metadata || {}).map(([k, v]) => [
            <Box component="dt" key={`${k}-k`} sx={{ color: 'text.secondary' }}>{k}</Box>,
            <Box component="dd" key={`${k}-v`} sx={{ m: 0, wordBreak: 'break-word' }}>{v}</Box>,
          ])}
        </Box>
      )}
      {item && sized && (
        <Box sx={{ position: 'relative', maxWidth: '90%', maxHeight: '90%', aspectRatio: `${item.width} / ${item.height}`, height: 420 }}>
          <ApiImage src={item.content_url} alt={item.file_name}
                    sx={{ width: '100%', height: '100%', objectFit: 'contain', display: 'block' }} />
          {boxes.map((b) => (
            <Box
              key={`${b.who}-${b.x}-${b.y}`}
              title={[b.note, `marked by ${b.who}`].filter(Boolean).join(' · ')}
              sx={{
                position: 'absolute', border: '2px solid #FEBC2E', borderRadius: '6px',
                left: `${(100 * b.x) / item.width}%`, top: `${(100 * b.y) / item.height}%`,
                width: `${(100 * b.w) / item.width}%`, height: `${(100 * b.h) / item.height}%`,
              }}
            />
          ))}
        </Box>
      )}
      {item && sized && (
        <Box sx={{ position: 'absolute', top: 12, left: 14, display: 'flex', gap: '6px' }}>
          <Tag>{item.file_name}</Tag>
          <Tag>{[...size, ...Object.values(item.metadata || {})].join(' · ')}</Tag>
        </Box>
      )}
      {item && sized && (
        <Box sx={{ position: 'absolute', top: { xs: 'auto', sm: 12 }, bottom: { xs: 12, sm: 'auto' }, right: 14, display: 'flex', gap: '6px' }}>
          {drawing.map((t) => <Tag key={t}>{`${TOOL_NAMES[t]}${toolKeys[t] ? ` ${toolKeys[t]}` : ''}`}</Tag>)}
          <Tag>Zoom 100%</Tag>
        </Box>
      )}
    </Box>
  );
}
