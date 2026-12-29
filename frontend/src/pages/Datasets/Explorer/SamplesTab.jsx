// The samples of a version, filterable by label and, for a build with synthetic rows, by original or synthetic;
// paged; text and table data fall back to the first records.
import { useCallback, useState } from 'react';
import { Box, Button, Chip, LinearProgress, ToggleButton, ToggleButtonGroup, Typography } from '@mui/material';
import { FileDetails, Panel } from '../../../components/ui';
import useApiData from '../../../hooks/useApiData';
import { getDetails, getSamples } from '../api';
import EpisodesPanel from './EpisodesPanel';
import SampleGrid from './SampleGrid';
import SampleList from './SampleList';
import RecordCards from './RecordCards';
import TableView from './TableView';
import { FORMATS } from './formats';


const VARIANTS = [['', 'All'], ['original', 'Original'], ['synthetic', 'Synthetic']];

export default function SamplesTab(props) {
  return props.modality === 'episodes'
    ? <EpisodesPanel datasetId={props.datasetId} version={props.version} />
    : <FileSamples {...props} />;
}

function FileSamples({ datasetId, version, classes, isMedia, modality, hasSynthetic = false }) {
  const formats = FORMATS[modality] || [];
  const [chosen, setChosen] = useState(null);
  const format = formats.some(([id]) => id === chosen) ? chosen : formats[0]?.[0] || 'raw';
  const [label, setLabel] = useState('');
  const [picked, setVariant] = useState('');
  const variant = hasSynthetic ? picked : '';
  const [more, setMore] = useState({ key: null, items: [], cursor: null });
  const key = `${version}|${label}|${variant}`;
  const loadSamples = useCallback(() => getSamples(datasetId, { version, label, variant }), [datasetId, version, label, variant]);
  const samples = useApiData(loadSamples);
  const loadDetails = useCallback(() => (isMedia ? Promise.resolve(null) : getDetails(datasetId)), [datasetId, isMedia]);
  const details = useApiData(loadDetails);
  const extra = more.key === key ? more : { items: [], cursor: null };
  const items = [...(samples.data?.items || []), ...extra.items];
  const nextCursor = extra.cursor ?? samples.data?.next_cursor;

  const loadMore = async () => {
    const page = await getSamples(datasetId, { version, label, variant, cursor: nextCursor });
    setMore({ key, items: [...extra.items, ...(page.items || [])], cursor: page.next_cursor || null });
  };

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
      {classes.length > 0 && (
        <Box sx={{ display: 'flex', gap: 0.75, flexWrap: 'wrap' }}>
          <Chip size="small" label="All" color={label ? 'default' : 'primary'} variant={label ? 'outlined' : 'filled'} onClick={() => setLabel('')} />
          {classes.map((c) => (
            <Chip key={c.name} size="small" label={`${c.name} · ${c.count.toLocaleString()}`} color={label === c.name ? 'primary' : 'default'}
                  variant={label === c.name ? 'filled' : 'outlined'} onClick={() => setLabel(c.name)} />
          ))}
        </Box>
      )}
      {hasSynthetic && (
        <ToggleButtonGroup size="small" exclusive value={variant} onChange={(_, v) => v !== null && setVariant(v)} aria-label="Original or synthetic" sx={{ alignSelf: 'flex-start' }}>
          {VARIANTS.map(([id, name]) => <ToggleButton key={name} value={id} sx={{ px: 1.5, textTransform: 'none' }}>{name}</ToggleButton>)}
        </ToggleButtonGroup>
      )}
      {formats.length > 0 && (
        <ToggleButtonGroup size="small" exclusive value={format} onChange={(_, v) => v && setChosen(v)} aria-label="Preview format" sx={{ alignSelf: 'flex-start' }}>
          {formats.map(([id, name]) => <ToggleButton key={id} value={id} sx={{ px: 1.5, textTransform: 'none' }}>{name}</ToggleButton>)}
        </ToggleButtonGroup>
      )}
      {isMedia ? (
        <Panel title="Samples">
          {samples.loading && <LinearProgress />}
          {samples.error && <Typography color="error" variant="body2">{samples.error}</Typography>}
          {items.length > 0
            ? (format === 'list' ? <SampleList items={items} /> : <SampleGrid items={items} />)
            : !samples.loading && <Typography variant="body2" sx={{
            color: "text.secondary"
          }}>No samples.</Typography>}
          {nextCursor && <Button size="small" sx={{ mt: 1 }} onClick={loadMore}>Show more</Button>}
        </Panel>
      ) : (
        <>
          {items.length > 0 && <Panel title="Samples"><SampleGrid items={items} /></Panel>}
          {format === 'table' && <Panel title="Rows"><TableView datasetId={datasetId} version={version} variant={variant} /></Panel>}
          {format === 'records' && details.data?.preview && <Panel title="Records"><RecordCards lines={details.data.preview.lines} /></Panel>}
          {format !== 'table' && format !== 'records' && details.data && <Panel title="First records"><FileDetails details={details.data} /></Panel>}
        </>
      )}
    </Box>
  );
}
