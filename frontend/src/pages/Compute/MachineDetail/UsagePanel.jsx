// A machine's CPU, memory, GPU or VRAM use over the last 24 hours (D28 M7): its series of GET /compute/utilization.
import { useState } from 'react';
import { Alert, Typography } from '@mui/material';
import { LineChart, Panel, SegmentedControl } from '../../../components/ui';
import { errorText } from '../../../hooks/useApiData';
import usePolling from '../../../hooks/usePolling';
import { getUtilization } from '../api';

const METRICS = [{ id: 'gpu', label: 'GPU' }, { id: 'cpu', label: 'CPU' }, { id: 'memory', label: 'Memory' }, { id: 'vram', label: 'VRAM' }];
const REFRESH_MS = 60000;

export default function UsagePanel({ machineId, name }) {
  const [metric, setMetric] = useState('cpu');
  const [state, setState] = useState({ series: null, error: null });

  const load = async (m = metric) => {
    try {
      setState({ series: await getUtilization(m, 24, machineId), error: null });
    } catch (err) {
      setState({ series: [], error: errorText(err) });
    }
  };
  usePolling(() => load(), { busy: false, fastMs: REFRESH_MS, idleMs: REFRESH_MS });
  const choose = (m) => { setMetric(m); load(m); };

  const label = METRICS.find((m) => m.id === metric).label;
  const series = state.series || [];
  return (
    <Panel
      variant="card"
      title="Usage, 24 h"
      actions={<SegmentedControl variant="pill" small value={metric} onChange={choose} options={METRICS} ariaLabel="Metric" />}
    >
      {state.error && <Alert severity="error">Could not load the usage: {state.error}</Alert>}
      {state.series && !state.error && (series.length ? (
        <LineChart
          ariaLabel={`${label} use of ${name} over 24 hours`} legend={false} palette="design" look="design"
          series={series.map((s) => ({ key: s.machine_id, label: s.name, points: s.points }))}
        />
      ) : (
        <Typography variant="body2" sx={{ color: 'text.secondary' }}>{`No ${label} samples in the last 24 hours.`}</Typography>
      ))}
    </Panel>
  );
}
