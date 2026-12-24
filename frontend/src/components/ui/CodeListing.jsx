// A read-only code listing with line numbers. `marks` highlights lines with a palette colour ({12: 'primary',
// 31: 'warning'}: a bar on the left and a light tint); the listing scrolls to `focusLine` when it changes.
// look="studio" uses the Code view design: 11 px mono, 36 px grey line numbers, fixed blue and amber tints.
import { useEffect, useRef } from 'react';
import { Box } from '@mui/material';
import { MONO_STACK } from '../Theme';
import { TokenSource } from './highlight.jsx';

const STUDIO_TINT = { primary: ['primary.main', 'graph.selectedTint'], warning: ['graph.customBar', 'graph.customTint'] };

export default function CodeListing({ source, marks = {}, focusLine, sx, look = 'default', language = 'python' }) {
  const ref = useRef(null);
  const studio = look === 'studio';
  useEffect(() => {
    if (!focusLine || !ref.current) return;
    ref.current.querySelector(`[data-line="${focusLine}"]`)?.scrollIntoView({ block: 'center', behavior: 'smooth' });
  }, [focusLine, source]);
  return (
    <Box
      ref={ref}
      sx={{
        fontFamily: studio ? MONO_STACK : 'monospace', fontSize: studio ? 11 : 12, lineHeight: studio ? 1.55 : '18px', py: 1,
        overflow: 'auto', height: '100%', ...sx,
      }}
    >
      <TokenSource code={source} language={language}>{(tokens, spans) => String(source || '').split('\n').map((text, i) => {
        const n = i + 1;
        const tone = marks[n];
        const tint = studio && STUDIO_TINT[tone];
        return (
          <Box
            key={n}
            data-line={n}
            sx={{
              display: 'flex', whiteSpace: 'pre', borderLeft: 3,
              borderColor: tint ? tint[0] : tone ? `${tone}.main` : 'transparent',
              bgcolor: tint ? tint[1] : tone ? (theme) => `color-mix(in srgb, ${theme.palette[tone].main} 12%, transparent)` : 'transparent',
            }}
          >
            <Box
              component="span"
              sx={studio
                ? { width: 36, flex: '0 0 36px', textAlign: 'right', pr: '12px', color: 'graph.lineNumber', userSelect: 'none' }
                : { width: 44, flex: '0 0 44px', textAlign: 'right', pr: 1.5, color: 'text.disabled', userSelect: 'none' }}
            >
              {n}
            </Box>
            <Box component="span" sx={studio && /^\s*(#|""")/.test(text) ? { color: tone === 'warning' ? 'warning.main' : 'success.main' } : undefined}>
              {(tokens[i] || []).length ? spans(tokens[i]) : ' '}
            </Box>
          </Box>
        );
      })}</TokenSource>
    </Box>
  );
}
