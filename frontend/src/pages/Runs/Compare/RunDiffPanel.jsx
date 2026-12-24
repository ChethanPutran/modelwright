// Two runs step by step (D22 §6.5, GET /pipelines/executions/{id}/diff): the first step whose configuration or inputs
// changed, and for each step whether it changed, was inherited unchanged, or exists in only one run.
import { Alert, Box } from '@mui/material';
import { Panel, cardHeadSx } from '../../../components/ui';
import useApiData from '../../../hooks/useApiData';
import { getRunDiff } from '../api';

const STATUS = { changed: 'Changed', inherited: 'Unchanged', added: 'Only in the second run', removed: 'Only in the first run' };
const COLOR = { changed: 'warning.main', inherited: 'text.secondary', added: 'info.main', removed: 'info.main' };
const lab = { fontSize: 11, color: 'text.secondary', lineHeight: 'normal', overflowWrap: 'anywhere', minWidth: 0 };
const shown = (v) => (v === null || v === undefined ? '—' : typeof v === 'object' ? JSON.stringify(v) : String(v));
const revision = (h) => [h.pipeline_revision != null ? `pipeline r${h.pipeline_revision}` : null,
  h.recipe_binding ? `recipe ${h.recipe_binding.revision} (${h.recipe_binding.requested})` : null].filter(Boolean).join(' · ') || 'no revision recorded';

export default function RunDiffPanel({ a, b }) {
  const diff = useApiData(() => a && b && getRunDiff(a, b), `diff|${a}|${b}`);
  const d = diff.data;
  if (diff.error) return <Alert severity="warning">{diff.error}</Alert>;
  if (!d) return null;
  return (
    <Panel variant="card" headerSx={cardHeadSx} title="What changed between the runs" sx={{ gap: '8px' }}>
      <Box sx={lab}>{`#${d.a.number ?? '?'}: ${revision(d.a)}   →   #${d.b.number ?? '?'}: ${revision(d.b)}`}</Box>
      <Box sx={{ fontSize: 12, fontWeight: 600 }}>
        {d.first_changed ? `First change: ${d.steps.find((s) => s.node_id === d.first_changed)?.name || d.first_changed}` : 'No step changed'}
      </Box>
      {d.steps.map((s) => (
        <Box key={s.node_id} sx={{ display: 'flex', flexDirection: 'column', gap: '2px', py: '4px', borderTop: 1, borderColor: 'divider' }}>
          <Box sx={{ display: 'flex', gap: '8px', fontSize: 12, alignItems: 'baseline' }}>
            <Box component="span" sx={{ fontWeight: 600 }}>{s.name}</Box>
            <Box component="span" sx={{ ...lab, color: COLOR[s.status] }}>{STATUS[s.status] || s.status}</Box>
          </Box>
          {(s.changes || []).map((c) => (
            <Box key={c.key} sx={{ ...lab, fontFamily: 'monospace' }}>{`${c.key}: ${shown(c.a)} → ${shown(c.b)}`}</Box>
          ))}
        </Box>
      ))}
    </Panel>
  );
}
