// A labelled one-line value (an id, a URL) in monospace with a copy button.
import { useState } from 'react';
import { Box, Button, Typography } from '@mui/material';
import { MONO_STACK } from '../Theme.jsx';

export default function CopyField({ label, value, labelWidth = 80 }) {
  const [copied, setCopied] = useState(false);
  const copy = () => {
    navigator.clipboard?.writeText(value || '');
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.25, px: 1.5, py: '9px', border: 1, borderColor: 'divider', borderRadius: 2, minWidth: 0 }}>
      <Typography sx={{ fontSize: 12, color: 'text.secondary', width: labelWidth, flexShrink: 0 }}>{label}</Typography>
      <Typography sx={{ fontFamily: MONO_STACK, fontSize: 12, lineHeight: '1.55 !important', flexGrow: 1, minWidth: 0 }} noWrap title={value}>{value}</Typography>
      <Button size="small" variant="outlined" onClick={copy} sx={{ minWidth: 0, height: 24, minHeight: 24, py: 0, px: 1.25, fontSize: 12 }}>
        {copied ? 'Copied' : 'Copy'}
      </Button>
    </Box>
  );
}
