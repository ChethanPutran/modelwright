// Exploratory data analysis (GET /datasets/{id}/eda): the charts worth looking at first for this kind of data, chosen
// by the backend, so a dataset of any modality gets its own set without a change here.
import { Alert, Box, LinearProgress } from '@mui/material';
import useApiData from '../../../hooks/useApiData';
import { getEda } from '../api';
import EdaChart from './EdaChart';

export default function EdaTab({ datasetId, version }) {
  const eda = useApiData(() => getEda(datasetId, version), `eda|${datasetId}|${version}`);
  if (eda.loading && !eda.data) return <LinearProgress />;
  if (eda.error) return <Alert severity="warning">{eda.error}</Alert>;
  const { charts = [], note } = eda.data || {};
  if (!charts.length) return <Alert severity="info">{note || 'There are no charts for this data yet.'}</Alert>;
  return (
    <Box sx={{ display: 'grid', gap: '14px', gridTemplateColumns: 'repeat(auto-fill, minmax(min(420px, 100%), 1fr))' }}>
      {charts.map((c) => <EdaChart key={c.id} spec={c} />)}
    </Box>
  );
}
