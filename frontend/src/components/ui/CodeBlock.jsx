// Read-only code or text in a bordered monospace block that scrolls. With a title or step it gets a header with a copy
// button (a command in a how-to); without one it is a plain block (YAML, JSON, logs). `look="design"` takes the
// API & SDK design: a tinted header, a blue step disc and a light grey code area (a plain block loses its border).
// `language` (yaml, json, python) colours the code; without it the language is guessed, and other text stays plain.
import { useState } from 'react';
import { Box, Button, Typography } from '@mui/material';
import { MONO_STACK } from '../Theme.jsx';
import { HighlightedText } from './highlight.jsx';

export default function CodeBlock({ code, children, title, step, aside, minHeight, maxHeight, sx, look = 'default', language }) {
  const design = look === 'design';
  const [copied, setCopied] = useState(false);
  const text = code ?? children;
  const hasHeader = title !== undefined || step !== undefined;
  const copy = () => {
    navigator.clipboard?.writeText(typeof text === 'string' ? text : '');
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  return (
    <Box
      sx={{
        border: design && !hasHeader ? 0 : 1, borderColor: 'divider', borderRadius: design && !hasHeader ? 2 : '10px', overflow: 'hidden',
        display: 'flex', flexDirection: 'column', ...sx,
      }}
    >
      {hasHeader && (
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, px: 1.5, py: design ? 1 : 0.75, borderBottom: 1, borderColor: 'divider', bgcolor: design ? 'background.inspector' : undefined }}>
          {step !== undefined && (
            <Box
              component="span"
              sx={{
                width: 18, height: 18, borderRadius: '50%', bgcolor: design ? 'background.tint' : 'action.selected',
                color: design ? 'info.main' : 'primary.main', fontSize: 11,
                fontWeight: 700, display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0,
              }}
            >
              {step}
            </Box>
          )}
          <Typography sx={{ fontSize: 13, fontWeight: 600, flexGrow: 1 }} noWrap>{title}</Typography>
          {aside && <Typography variant="caption" noWrap sx={{
            color: "text.secondary"
          }}>{aside}</Typography>}
          <Button size="small" variant="outlined" onClick={copy} sx={{ minWidth: 0, py: 0, px: 1, fontSize: 11, ...(design ? { minHeight: 22, height: 22 } : {}) }}>
            {copied ? 'Copied' : 'Copy'}
          </Button>
        </Box>
      )}
      <Box
        component="pre"
        sx={{
          m: 0, px: 1.5, py: 1.25, bgcolor: design ? 'background.subtle' : hasHeader ? 'action.hover' : 'background.paper',
          fontFamily: MONO_STACK, fontSize: hasHeader || design ? 11.5 : 12, lineHeight: 1.55, whiteSpace: 'pre', overflow: 'auto',
          flexGrow: 1, minHeight: minHeight ?? (hasHeader || design ? undefined : 120), maxHeight,
        }}
      >
        {typeof text === 'string' ? <HighlightedText code={text} language={language} /> : text}
      </Box>
    </Box>
  );
}
