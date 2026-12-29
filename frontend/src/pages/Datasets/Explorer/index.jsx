// Dataset explorer (d21 "DatasetExplorer", /datasets/:datasetId): samples, statistics, quality checks and versions of
// one dataset version. Opened from the Datasets list.
import { useCallback, useMemo, useState } from 'react';
import { Alert, Box, Button, LinearProgress, Link } from '@mui/material';
import { Link as RouterLink, useNavigate, useParams, useSearchParams } from 'react-router-dom';
import SelectBox from '../../../components/ui/SelectBox';
import { flowingBleedSx } from '../../../components/ui';
import PageHeading from '../../../components/ui/PageHeading';
import DiscussionButton from '../../../components/collaboration/DiscussionButton';
import SegmentedControl from '../../../components/ui/SegmentedControl';
import useApiData from '../../../hooks/useApiData';
import { setBuilderPrefill } from '../../../utils/builderPrefill';
import { getDataset, getProfile, getQuality, getStatistics, getVersionDiff, getVersions, listDatasets } from '../api';
import { STAGE_DEFINITIONS } from '../../../constants/pipelineStages';
import { builderTarget } from '../builderTarget';
import { producerInfo } from '../producer';
import EdaTab from './EdaTab';
import QualityTab from './QualityTab';
import SamplesTab from './SamplesTab';
import StatisticsTab from './StatisticsTab';
import VersionsTab from './VersionsTab';
import LineageStrip from '../../../components/lineage/LineageStrip';

const TABS = [
  { id: 'samples', label: 'Samples' },
  { id: 'statistics', label: 'Statistics' },
  { id: 'eda', label: 'Explore' },
  { id: 'quality', label: 'Quality' },
  { id: 'versions', label: 'Versions' },
];
const UNIT = { image: 'images', video: 'clips', text: 'records', table: 'rows', episodes: 'episodes' };
const day = (iso) => new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' });

export default function DatasetExplorer() {
  const { datasetId } = useParams();
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const tab = TABS.some((t) => t.id === params.get('tab')) ? params.get('tab') : 'statistics';
  const [picked, setPicked] = useState(null);

  const list = useApiData(listDatasets);
  const loadSummary = useCallback(() => getDataset(datasetId), [datasetId]);
  const summary = useApiData(loadSummary);
  const loadVersions = useCallback(() => getVersions(datasetId), [datasetId]);
  const versions = useApiData(loadVersions);

  const versionList = useMemo(() => versions.data || [], [versions.data]);
  const version = picked || summary.data?.current_version || versionList.find((v) => v.is_current)?.version || versionList[0]?.version;
  const selectedVersion = versionList.find((v) => v.version === version);

  const loadStats = useCallback(() => (version ? getStatistics(datasetId, version) : Promise.resolve(null)), [datasetId, version]);
  const stats = useApiData(loadStats);
  const loadQuality = useCallback(() => (version ? getQuality(datasetId, version) : Promise.resolve(null)), [datasetId, version]);
  const quality = useApiData(loadQuality);
  // Only a table, time series or text dataset has a profile; images and other files have statistics and checks.
  const profiled = ['table', 'text'].includes(summary.data?.modality);
  const loadProfile = useCallback(() => (version && profiled ? getProfile(datasetId, version) : Promise.resolve(null)), [datasetId, version, profiled]);
  const profile = useApiData(loadProfile);
  const targetChanged = () => { profile.reload(); stats.reload(); quality.reload(); summary.reload(); };
  const parent = selectedVersion?.parent_version;
  const loadDiff = useCallback(
    () => (version && parent ? getVersionDiff(datasetId, version, parent) : Promise.resolve(null)),
    [datasetId, version, parent],
  );
  const diff = useApiData(loadDiff);

  // The uploaded dataset as the list knows it; the planned summary adds counts and the current version.
  const listed = (list.data || []).find((d) => d.id === datasetId);
  const dataset = { ...(summary.data || {}), ...(listed || {}) };
  // Each version is an upload of its own, with its own path.
  const versionPath = (list.data || []).find((d) => d.name === listed?.name && d.version === version)?.path || listed?.path;
  const unit = UNIT[summary.data?.modality] || 'items';
  const producer = summary.data?.produced_by;
  const counts = [
    summary.data?.item_count != null ? `${summary.data.item_count.toLocaleString()} ${unit}` : null,
    summary.data?.class_count != null ? `${summary.data.class_count} ${summary.data.class_noun || 'classes'}` : null,
  ].filter(Boolean).join(' · ');
  const made = producerInfo(producer, summary.data?.item_count);
  const producerName = made?.name;
  const producerVerb = made?.verb;
  const producerTo = made?.to;
  const syntheticNote = made?.synthetic;
  // A stable node, so the toolbar heading is not set again on every render.
  const subtitle = useMemo(() => (
    <>
      {producerName
        ? <>{`${counts}${counts ? ' · ' : ''}${producerVerb} `}<Link component={RouterLink} to={producerTo} underline="none" sx={{ color: 'primary.dark' }}>{producerName}</Link>{syntheticNote ? ` · ${syntheticNote}` : ''}</>
        : `${counts}${counts ? ' · ' : ''}uploaded`}
    </>
  ), [counts, producerName, producerVerb, producerTo, syntheticNote]);

  const target = builderTarget(dataset, STAGE_DEFINITIONS);
  const useInPipeline = () => {
    setBuilderPrefill(target.stage, target.config);
    navigate('/dashboard?tab=builder');
  };
  const setTab = (value) => {
    const next = new URLSearchParams(params);
    next.set('tab', value);
    setParams(next, { replace: true });
  };

  return (
    <Box sx={{ ...flowingBleedSx, flexDirection: 'column' }}>
      <PageHeading back={{ to: '/datasets', label: 'Datasets' }} title={dataset.name || datasetId} subtitle={subtitle}>
        {versionList.length > 0 && (
          <SelectBox aria-label="Version" value={version} onChange={(e) => setPicked(e.target.value)}>
            {versionList.map((v) => <option key={v.version} value={v.version}>{v.is_current ? `${v.version} · ${day(v.created_at)}` : v.version}</option>)}
          </SelectBox>
        )}
        <SegmentedControl variant="pill" ariaLabel="View" value={tab} onChange={setTab} options={TABS} />
        <DiscussionButton target={{ kind: 'dataset', id: datasetId }} label={`Dataset ${dataset.name || datasetId}`} />
        <Button variant="outlined" disabled={!dataset.path || !target} onClick={useInPipeline}>Use in Pipeline</Button>
      </PageHeading>
      {(summary.loading || stats.loading) && <LinearProgress />}
      <Box sx={{ p: '16px 20px', display: 'flex', flexDirection: 'column', gap: '14px', overflowY: 'auto' }}>
      {summary.error && <Alert severity="error">{summary.error}</Alert>}
      <LineageStrip uri={versionPath} label={dataset.name} />

      {tab === 'statistics' && (
        <StatisticsTab stats={stats.data} quality={quality.data} profile={profile.data} profileLoading={profile.loading} profileError={profile.error} datasetId={datasetId} onTargetChange={targetChanged} versions={versionList} version={version} diff={diff.data} unit={unit}
                       classNoun={(summary.data?.class_noun || 'classes').replace(/sses$/, 'ss').replace(/s$/, '')} />
      )}
      {tab === 'samples' && (
        <SamplesTab datasetId={datasetId} version={version} classes={stats.data?.classes || []} isMedia={['image', 'video'].includes(summary.data?.modality)} modality={summary.data?.modality}
          hasSynthetic={(producer?.synthetic_rows || 0) > 0} />
      )}
      {tab === 'eda' && <EdaTab datasetId={datasetId} version={version} />}
      {tab === 'quality' && <QualityTab datasetId={datasetId} version={version} quality={quality.data} />}
      {tab === 'versions' && (
        <VersionsTab versions={versionList} selected={version} onSelect={setPicked} diff={diff.data} unit={unit} />
      )}
      </Box>
    </Box>
  );
}
