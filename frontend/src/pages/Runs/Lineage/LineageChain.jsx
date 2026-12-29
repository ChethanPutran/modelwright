// A lineage chain as cards joined by arrows (newest on the left), as the Lineage design draws it: a kind square and
// name, the item's name and one detail line; the selected artifact has a 2 px accent border. A card opens what it
// stands for.
import { Box, ButtonBase } from '@mui/material';

const KIND = {
  deployment: ['Deployment', 'run.done'],
  model: ['Model', 'primary.main'],
  run: ['Run', 'orange.main'],
  dataset: ['Dataset', 'secondary.main'],
  pipeline: ['Data pipeline', 'text.secondary'],
  raw: ['Raw data', 'home.faint'],
  graph: ['Model graph', 'text.secondary'],
  model_graph: ['Model graph revision', 'text.secondary'],
  tokenizer: ['Tokenizer', 'text.secondary'],
  report: ['Evaluation report', 'text.secondary'],
  predictions: ['Predictions', 'text.secondary'],
};
const lab = { fontSize: 12, color: 'text.secondary', lineHeight: 'normal' };
const clip = { overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: '100%' };

export default function LineageChain({ items, onOpen }) {
  return (
    <Box sx={{ display: 'flex', alignItems: 'stretch', overflowX: { xs: 'auto', lg: 'hidden' }, overflowY: 'hidden' }}>
      {items.map((n, i) => {
        const [name, color] = KIND[n.kind] || [n.kind, 'text.disabled'];
        return (
          <Box key={n.key} sx={{ display: 'contents' }}>
            <ButtonBase
              onClick={() => onOpen(n)}
              sx={{
                flex: { xs: '1 0 150px', lg: '1 1 0' }, minWidth: 0, maxWidth: { xs: 240, lg: 'none' }, font: 'inherit', flexDirection: 'column', alignItems: 'flex-start', justifyContent: 'flex-start', gap: '3px', p: '9px 10px', borderRadius: '10px',
                textAlign: 'left', border: n.selected ? 2 : 1, borderColor: n.selected ? 'primary.main' : 'divider', bgcolor: 'background.paper',
              }}
            >
              <Box sx={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <Box sx={{ width: 8, height: 8, borderRadius: '2px', bgcolor: color }} />
                <Box component="span" sx={lab}>{name}</Box>
              </Box>
              <Box component="span" sx={{ fontSize: 12, fontWeight: 600, lineHeight: 'normal', ...clip }} title={n.label}>{n.label}</Box>
              <Box component="span" sx={{ ...lab, ...clip }} title={n.sub}>{n.sub}</Box>
            </ButtonBase>
            {i < items.length - 1 && (
              <Box component="span" aria-hidden sx={{ flex: '0 0 26px', display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'home.faint', fontSize: 14 }}>←</Box>
            )}
          </Box>
        );
      })}
    </Box>
  );
}
