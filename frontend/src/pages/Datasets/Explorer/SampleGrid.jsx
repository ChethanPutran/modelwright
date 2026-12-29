// Sample thumbnails (or file names when there is no picture) with their label and note.
import { Box, Typography } from '@mui/material';
import ApiImage from '../../../components/ui/ApiImage';

export default function SampleGrid({ items, size = 160 }) {
  return (
    <Box sx={{ display: 'grid', gap: 1.25, gridTemplateColumns: `repeat(auto-fill, minmax(${size}px, 1fr))` }}>
      {items.map((s) => (
        <Box key={s.sample_id} sx={{ border: 1, borderColor: 'divider', borderRadius: '8px', overflow: 'hidden' }}>
          <Box sx={{ aspectRatio: '4 / 3', bgcolor: 'action.hover', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
            {/* Loaded through the API client: a plain <img src> sends no project or auth header (ISS-0222). */}
            <ApiImage src={s.content_url} params={{ thumb: size }} alt={s.path} sx={{ width: '100%', height: '100%', objectFit: 'cover' }} />
          </Box>
          <Box sx={{ p: 0.75 }}>
            <Typography sx={{ fontSize: 12, fontFamily: 'ui-monospace, Menlo, monospace' }} noWrap title={s.path}>{s.path}</Typography>
            {s.label && <Typography variant="caption" component="div" noWrap sx={{
              color: "text.secondary"
            }}>{s.label}</Typography>}
            {s.note && <Typography variant="caption" component="div" title={s.note} noWrap sx={{
              color: "warning.main"
            }}>{s.note}</Typography>}
          </Box>
        </Box>
      ))}
    </Box>
  );
}
