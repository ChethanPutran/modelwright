// Compare (/compare): the start screen of saved comparisons and "Compare new", or, once a kind is chosen
// (/compare?kind=train, or a link with ?runs= whose first run names it), the comparison of runs of that kind;
// ?experiment= opens an experiment.
import { LinearProgress } from '@mui/material';
import { useSearchParams } from 'react-router-dom';
import useApiData from '../../../hooks/useApiData';
import { listRuns } from '../api';
import CompareExperiment from './CompareExperiment';
import CompareHome from './CompareHome';
import CompareRuns from './CompareRuns';

export default function Compare() {
  const [params] = useSearchParams();
  const kindParam = params.get('kind');
  const firstRun = (params.get('runs') || '').split(',').filter(Boolean)[0] || null;
  // A link made before comparisons were typed (?runs=a,b) names no kind: it is the kind of its first run.
  const runs = useApiData(() => (firstRun && !kindParam ? listRuns(100) : Promise.resolve([])), `compare-kind|${firstRun}|${kindParam}`);

  if (params.get('experiment')) return <CompareExperiment id={params.get('experiment')} />;
  if (kindParam) return <CompareRuns kind={kindParam} />;
  if (firstRun) {
    if (runs.loading) return <LinearProgress />;
    const kind = (runs.data || []).find((r) => r.execution_id === firstRun)?.compare_kind;
    if (kind) return <CompareRuns kind={kind} />;
  }
  return <CompareHome />;
}
