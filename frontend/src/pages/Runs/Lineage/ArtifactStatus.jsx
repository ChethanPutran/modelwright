// Whether the selected artifact still matches what it was made from (D22 §6.5, GET /pipelines/lineage/status):
// current, stale (an input changed but it still works), invalid (changed in a breaking way) or unknown.
import { Alert, Box } from '@mui/material';
import useApiData from '../../../hooks/useApiData';
import { getArtifactStatus } from '../api';

const SEVERITY = { current: 'success', stale: 'warning', invalid: 'error', unknown: 'info' };
const TITLE = {
  current: 'Up to date with its inputs',
  stale: 'An input changed since it was made; it should still work',
  invalid: 'An input changed in a breaking way; evaluation, inference and deployment refuse it',
  unknown: 'Its inputs were not recorded, so it cannot be checked',
};

export default function ArtifactStatus({ uri, quiet = false }) {
  const found = useApiData(() => uri && getArtifactStatus(uri), `status|${uri}`);
  const s = found.data;
  if (!s || (quiet && (s.status === 'current' || s.status === 'unknown'))) return null; // a screen of its own warns only when something is wrong
  return (
    <Alert severity={SEVERITY[s.status] || 'info'} sx={{ alignItems: 'flex-start' }}>
      <Box sx={{ fontWeight: 600 }}>{TITLE[s.status] || s.status}</Box>
      {s.changes.map((c) => (
        <Box key={c.input} sx={{ fontSize: 12, mt: '4px' }}>
          <Box component="span" sx={{ fontFamily: 'monospace' }}>{String(c.input).split(/[\\/]/).filter(Boolean).pop()}</Box>
          {c.reasons.length ? `: ${c.reasons.join('; ')}` : ': content changed'}
        </Box>
      ))}
    </Alert>
  );
}
