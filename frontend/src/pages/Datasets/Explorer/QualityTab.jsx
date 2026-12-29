// Every quality check of a version; a check that lists its samples opens them below.
import { useCallback, useState } from 'react';
import { Box, Button, LinearProgress, Typography } from '@mui/material';
import { Panel } from '../../../components/ui';
import CheckList from '../../../components/ui/CheckList';
import useApiData from '../../../hooks/useApiData';
import { getQualityItems } from '../api';
import SampleGrid from './SampleGrid';
import { checkRows } from './quality';

export default function QualityTab({ datasetId, version, quality }) {
  const [open, setOpen] = useState(null);
  const loadItems = useCallback(
    () => (open ? getQualityItems(datasetId, open.id, version) : Promise.resolve(null)),
    [datasetId, open, version],
  );
  const items = useApiData(loadItems);
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
      <Panel title="Quality checks">
        {quality?.length ? <CheckList items={checkRows(quality, true)} onOpen={setOpen} /> : <Typography variant="body2" sx={{
          color: "text.secondary"
        }}>No checks yet.</Typography>}
      </Panel>
      {open && (
        <Panel title={open.title} actions={<Button size="small" onClick={() => setOpen(null)}>Close</Button>}>
          {items.loading && <LinearProgress />}
          {items.error && <Typography color="error" variant="body2">{items.error}</Typography>}
          {items.data && <SampleGrid items={items.data.items || []} size={140} />}
        </Panel>
      )}
    </Box>
  );
}
