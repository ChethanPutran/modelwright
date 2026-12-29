// The first records of a text dataset, one card each, in place of the raw block.
import { Box, Typography } from '@mui/material';

export default function RecordCards({ lines }) {
  const records = (lines || []).filter((l) => l.trim() !== '');
  if (!records.length) return (
    <Typography variant="body2" sx={{
      color: "text.secondary"
    }}>No records.</Typography>
  );
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
      {records.map((text, i) => (
        <Box key={i} sx={{ display: 'flex', gap: 1.5, p: 1.25, border: 1, borderColor: 'divider', borderRadius: '8px' }}>
          <Typography
            variant="caption"
            sx={{
              color: "text.secondary",
              minWidth: 24,
              textAlign: 'right'
            }}>{i + 1}</Typography>
          <Typography variant="body2" sx={{ whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>{text}</Typography>
        </Box>
      ))}
    </Box>
  );
}
