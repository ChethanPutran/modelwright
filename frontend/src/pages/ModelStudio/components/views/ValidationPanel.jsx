// Validation (d21 "Validation"): the Problems tab of the studio's right panel. Problems of the edited definition
// grouped by severity, each with its reason, one-click fixes and "Show node". Data: the report of
// POST /model-studio/validate the studio already holds.
import { Box, Button, CircularProgress, Link, Typography } from '@mui/material';

const GROUPS = [
  { severity: 'error', label: 'Errors', title: 'Error', mark: '✕', color: 'error.main' },
  { severity: 'warning', label: 'Warnings', title: 'Warning', mark: '▲', color: 'warning.main' },
  { severity: 'info', label: 'Info', title: 'Info', mark: 'i', color: 'info.main' },
];
const LAB = { fontSize: 12, color: 'text.secondary' };
const FIX = { height: 24, minHeight: 24, fontSize: 12, fontWeight: 400, px: '9px', py: 0, whiteSpace: 'nowrap', maxWidth: '100%', overflow: 'hidden', textOverflow: 'ellipsis', display: 'inline-block' };

function Problem({ d, group, nodeLabel, onFix, onSelect }) {
  return (
    <Box
      sx={{
        display: 'flex', flexDirection: 'column', gap: '6px', p: '10px 11px', border: 1, borderColor: 'divider',
        borderLeft: 3, borderLeftColor: group.color, borderRadius: '8px', bgcolor: 'background.paper', fontSize: 12, lineHeight: 1.42,
      }}
    >
      <Box sx={{ display: 'flex', gap: '6px', alignItems: 'baseline' }}>
        <Box component="span" sx={{ fontWeight: 700, color: group.color }}>{group.mark} {group.title}</Box>
        {d.node && <Box component="span" sx={LAB}>· {nodeLabel(d.node)}</Box>}
      </Box>
      {/* The headline without the node prefix when the validator gives one (the node is named above). */}
      <Box component="span" sx={{ fontWeight: 600 }} title={d.title ? `${d.code}: ${d.message}` : d.code}>{d.title || d.message}</Box>
      {d.detail && <Box component="span" sx={{ color: 'text.secondary' }}>{d.detail}</Box>}
      <Box sx={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
        {(d.fixes || []).map((fix, j) => (
          <Button key={j} variant="outlined" onClick={() => onFix(fix.op)} sx={{ ...FIX, color: j === 0 ? 'primary.dark' : 'text.primary' }}>
            {fix.label}
          </Button>
        ))}
        {d.node && (
          <Link component="button" underline="none" onClick={() => onSelect(d.node)} sx={{ fontSize: 12, alignSelf: 'center', color: 'primary.dark' }}>Show node</Link>
        )}
      </Box>
    </Box>
  );
}

export default function ValidationPanel({ report, definition, catalog, onSelect, onFix }) {
  const diagnostics = report?.diagnostics || [];
  const nodeLabel = (id) => {
    const n = definition?.nodes?.find((x) => x.id === id);
    return n?.label || (n && catalog?.byId?.[n.op]?.label) || id;
  };

  return (
    <Box sx={{ p: '10px 12px', display: 'flex', flexDirection: 'column', gap: '6px' }}>
      {!report && (
        <Box sx={{ display: 'flex', gap: 1, alignItems: 'center', fontSize: 12 }}><CircularProgress size={14} />Checking…</Box>
      )}
      {report && diagnostics.length === 0 && <Typography sx={{ fontSize: 12 }}>No problems. Every edge has a checked shape.</Typography>}
      {GROUPS.map((g) => {
        // In graph order, so the list reads along the model (problems without a node last).
        const rank = (d) => {
          const i = (definition?.nodes || []).findIndex((n) => n.id === d.node);
          return i < 0 ? Infinity : i;
        };
        const items = diagnostics.filter((d) => (d.severity || 'info') === g.severity).sort((a, b) => rank(a) - rank(b));
        if (!items.length) return null;
        return (
          <Box key={g.severity} sx={{ display: 'contents' }}>
            <Box sx={{ fontSize: 12, fontWeight: 600, color: 'text.secondary', p: '6px 2px 0', display: 'flex', gap: '6px' }}>
              <Box component="span" sx={{ color: g.color }}>{g.mark}</Box>{g.label} ({items.length})
            </Box>
            {items.map((d, i) => (
              <Problem key={`${d.code}-${i}`} d={d} group={g} nodeLabel={nodeLabel} onFix={onFix} onSelect={onSelect} />
            ))}
          </Box>
        );
      })}
      {report && (
        <Box component="span" sx={{ ...LAB, p: '4px 2px', lineHeight: 1.45 }}>
          Checked as you edit: structure, parameters, shapes, dtypes, device support and memory.
        </Box>
      )}
    </Box>
  );
}
