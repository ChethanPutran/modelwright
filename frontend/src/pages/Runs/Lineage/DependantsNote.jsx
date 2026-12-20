// What was made from a dataset version and whether it is still up to date (D22 §7, GET /pipelines/lineage/impact):
// "3 models and runs depend on this version; 1 is stale, 1 invalid". Nothing shows when nothing depends on it.
import { Alert } from '@mui/material';
import useApiData from '../../../hooks/useApiData';
import { getImpact } from '../api';

export default function DependantsNote({ uri }) {
  const found = useApiData(() => uri && getImpact(uri), `impact|${uri}`);
  const made = (found.data?.nodes || []).filter((n) => n.uri !== uri);
  if (!made.length) return null;
  const count = (status) => made.filter((n) => n.status === status).length;
  const stale = count('stale');
  const invalid = count('invalid');
  const parts = [stale ? `${stale} stale` : null, invalid ? `${invalid} invalid (a breaking change)` : null].filter(Boolean);
  return (
    <Alert severity={invalid ? 'error' : stale ? 'warning' : 'info'}>
      {`${made.length} ${made.length === 1 ? 'artifact was' : 'artifacts were'} made from this dataset`}
      {parts.length ? `; ${parts.join(', ')}.` : '; all are up to date.'}
    </Alert>
  );
}
