// The dotted alignment lines drawn over a canvas while a card is dragged (utils/alignGuides.js). `guides` are in flow
// coordinates and `viewport` is the canvas's {x, y, zoom}, so the lines follow panning and zooming.
import { Box } from '@mui/material';

const OVERSHOOT = 14; // px the line runs past the cards it joins

export default function AlignGuideLines({ guides, viewport }) {
  if (!guides?.length) return null;
  const { x, y, zoom } = viewport;
  return (
    <Box component="svg" aria-hidden="true" sx={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none', zIndex: 5, color: 'primary.main', overflow: 'visible' }}>
      {guides.map((g) => (g.axis === 'x'
        ? <line key={`x${g.at}`} x1={g.at * zoom + x} x2={g.at * zoom + x} y1={g.from * zoom + y - OVERSHOOT} y2={g.to * zoom + y + OVERSHOOT} stroke="currentColor" strokeWidth="1" strokeDasharray="4 4" />
        : <line key={`y${g.at}`} y1={g.at * zoom + y} y2={g.at * zoom + y} x1={g.from * zoom + x - OVERSHOOT} x2={g.to * zoom + x + OVERSHOOT} stroke="currentColor" strokeWidth="1" strokeDasharray="4 4" />))}
    </Box>
  );
}
