// Uploaded datasets (CSV, Parquet, JSONL, JSON, TXT, or a ZIP such as an image folder): the newest version of each
// in the list pane, and the chosen one on the right as a preview of its files, its statistics or its versions. Files
// live under DATA_STORAGE_PATH/uploads (/datasets API); counts, statistics, quality checks and versions come from the
// planned dataset endpoints (d21 "Datasets"). Without datasets the screen is the Datasets empty state; ?upload=1 (an
// empty state's Upload… elsewhere) opens the file picker on arrival.
import { useEffect, useMemo, useRef, useState } from 'react';
import { Alert, Box, Button, LinearProgress } from '@mui/material';
import { useNavigate, useSearchParams } from 'react-router-dom';
import SelectBox from '../../components/ui/SelectBox';
import { MasterList, SegmentedControl, useConfirm } from '../../components/ui';
import PageHeading from '../../components/ui/PageHeading';
import ProjectEmptyScreen from '../../components/ProjectEmptyScreen';
import useApiData from '../../hooks/useApiData';
import { apiService } from '../../services/api';
import { setBuilderPrefill } from '../../utils/builderPrefill';
import { formatBytes } from '../../utils/format';
import { getDataset, getProfile, getQuality, getStatistics, getVersionDiff, getVersions } from './api';
import { STAGE_DEFINITIONS } from '../../constants/pipelineStages';
import { builderTarget } from './builderTarget';
import { producerInfo } from './producer';
import DatasetStatistics from './DatasetStatistics';
import ProfilePanels from './ProfilePanels';
import VersionsTab from './Explorer/VersionsTab';
import SamplesTab from './Explorer/SamplesTab';
import LineageStrip from '../../components/lineage/LineageStrip';
import DependantsNote from '../Runs/Lineage/DependantsNote';
import Can from '../../components/ui/Can.jsx';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined } from '@mui/icons-material';

const ACCEPT = '.csv,.parquet,.jsonl,.json,.txt,.zip';
const VIEWS = [
  { id: 'preview', label: 'Preview' },
  { id: 'statistics', label: 'Statistics' },
  { id: 'versions', label: 'Versions' },
];
const UNIT = { image: 'images', video: 'clips', text: 'records', table: 'rows', episodes: 'episodes' };
const viewSx = { '& .MuiToggleButton-root': { px: '12px', '&.Mui-selected, &.Mui-selected:hover': { fontWeight: 400 } } };
const errText = (err) => (typeof err?.detail === 'string' ? err.detail : err?.message || 'Request failed');
const monthDay = (seconds) => new Date(seconds * 1000).toLocaleDateString('en-US', { month: 'short', day: 'numeric' });

/** The newest upload of each name (the list is newest first). */
const newestByName = (datasets) => {
  const seen = new Set();
  return datasets.filter((d) => !seen.has(d.name) && seen.add(d.name));
};

export default function Datasets() {
  const navigate = useNavigate();
  const input = useRef(null);
  const [params, setParams] = useSearchParams();
  const wantsUpload = params.get('upload') === '1';
  const [selectedId, setSelectedId] = useState(null);
  const [view, setView] = useState('statistics');
  const [picked, setPicked] = useState(null);
  const [progress, setProgress] = useState(null);
  const [message, setMessage] = useState(null);
  const [dragging, setDragging] = useState(false);

  const list = useApiData(() => apiService.listDatasets(), 'datasets');
  const datasets = useMemo(() => newestByName(list.data || []), [list.data]);
  const dataset = datasets.find((d) => d.id === selectedId) || datasets[0] || null;
  const id = dataset?.id;
  const summary = useApiData(() => id && getDataset(id), `summary|${id}`);
  const versions = useApiData(() => id && getVersions(id), `versions|${id}`);
  const versionList = versions.data || [];
  const version = (picked && picked.id === id && picked.version) || summary.data?.current_version || versionList.find((v) => v.is_current)?.version;
  const selectedVersion = versionList.find((v) => v.version === version);
  const stats = useApiData(() => id && version && getStatistics(id, version), `stats|${id}|${version}`);
  const quality = useApiData(() => id && version && getQuality(id, version), `quality|${id}|${version}`);
  // Only a table, time series or text dataset has a profile; images and other files have statistics and checks.
  const profiled = ['table', 'text'].includes(summary.data?.modality);
  const profile = useApiData(() => id && version && profiled && getProfile(id, version), `profile|${id}|${version}|${profiled}`);
  const targetChanged = () => { profile.reload(); stats.reload(); quality.reload(); summary.reload(); };
  const parent = selectedVersion?.parent_version;
  const diff = useApiData(() => id && version && parent && view === 'versions' && getVersionDiff(id, version, parent), `diff|${id}|${version}|${view}`);

  // Each version is an upload of its own, with its own path.
  const versionPath = (list.data || []).find((d) => d.name === dataset?.name && d.version === version)?.path || dataset?.path;
  const s = summary.data;
  const unit = UNIT[s?.modality] || 'items';
  const made = producerInfo(s?.produced_by, s?.item_count);
  const subtitle = dataset ? [
    s?.item_count != null && `${s.item_count.toLocaleString('en-US')} ${unit}`,
    s?.class_count != null && `${s.class_count} ${s.class_noun || 'classes'}`,
    formatBytes(dataset.size_bytes),
    `${made ? `${made.verb} ${made.name}` : 'uploaded'} ${monthDay(dataset.created_at)}`,
    made?.synthetic,
  ].filter(Boolean).join(' · ') : null;

  const upload = async (files) => {
    for (const file of Array.from(files || [])) {
      setProgress(0);
      try {
        const meta = await apiService.uploadDataset(file, setProgress);
        setSelectedId(meta.id);
        setMessage({ severity: 'success', text: `Uploaded ${meta.name} (${meta.kind_label}, ${formatBytes(meta.size_bytes)})` });
      } catch (err) {
        setMessage({ severity: 'error', text: `${file.name}: ${errText(err)}` });
      }
    }
    setProgress(null);
    list.reload();
  };

  useEffect(() => {
    if (!wantsUpload) return;
    // Still within the click that opened this screen, so the browser lets the picker open.
    input.current?.click();
    setParams((p) => { const next = new URLSearchParams(p); next.delete('upload'); return next; }, { replace: true });
  }, [wantsUpload, setParams]);

  // Each version is an upload of its own (DELETE /datasets/{id} removes one); the others stay.
  const [confirm, confirmDialog] = useConfirm();
  const removeVersion = async () => {
    const upload = (list.data || []).find((d) => d.name === dataset.name && d.version === version) || dataset;
    const others = versionList.length - 1;
    const ok = await confirm({
      title: `Delete ${upload.title || upload.name}${upload.version ? ` ${upload.version}` : ''}?`,
      message: others > 0
        ? `Its files are deleted; the other ${others} ${others === 1 ? 'version stays' : 'versions stay'}. A labeling task or data pipeline that reads it blocks the delete; saved runs that read it will fail.`
        : 'Its files are deleted. A labeling task or data pipeline that reads it blocks the delete; saved runs that read it will fail.',
      confirmLabel: 'Delete', destructive: true,
    });
    if (!ok) return;
    try {
      await apiService.deleteDataset(upload.id);
      setMessage({ severity: 'success', text: `Deleted ${upload.name}${upload.version ? ` ${upload.version}` : ''}.` });
      setSelectedId(null);
      setPicked(null);
      list.reload();
    } catch (err) {
      setMessage({ severity: 'error', text: errText(err) });
    }
  };

  const target = dataset ? builderTarget(dataset, STAGE_DEFINITIONS) : null;
  const useInPipeline = () => {
    setBuilderPrefill(target.stage, target.config);
    navigate('/dashboard?tab=builder');
  };

  const picker = <input ref={input} type="file" accept={ACCEPT} multiple hidden onChange={(e) => { upload(e.target.files); e.target.value = ''; }} />;
  if (list.data && datasets.length === 0) {
    return (
      <>
        {picker}
        <ProjectEmptyScreen area="datasets" title="Datasets" onAction={{ dataset_upload: () => input.current?.click() }}>
          {progress !== null && <LinearProgress variant={progress ? 'determinate' : 'indeterminate'} value={Math.round((progress || 0) * 100)} />}
      {message && <Alert severity={message.severity} onClose={() => setMessage(null)}>{message.text}</Alert>}
        </ProjectEmptyScreen>
      </>
    );
  }

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px', lineHeight: 'normal' }}>
      {picker}
      {confirmDialog}
      <MasterList
        title="Datasets"
        width={270}
        inline
        actions={(
          <Can action="write" what="import a dataset"><Button variant="outlined" disabled={progress !== null} onClick={() => input.current?.click()}
                  sx={{ height: 26, minHeight: 26, px: '10px', fontSize: 12 }}>
            Import…
          </Button></Can>
        )}
        items={datasets.map((d) => ({
          id: d.id,
          primary: d.title || d.name,
          secondary: [d.kind_short_label || d.kind_label, d.version].filter(Boolean).join(' · '),
        }))}
        selectedId={dataset?.id}
        onSelect={(next) => { setSelectedId(next); setPicked(null); }}
        loading={list.loading}
        empty="No datasets yet."
        footer={(
          <Box
            role="button"
            tabIndex={0}
            aria-label="Drop files or a folder here to upload"
            onClick={() => input.current?.click()}
            onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') input.current?.click(); }}
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => { e.preventDefault(); setDragging(false); upload(e.dataTransfer.files); }}
            sx={{
              p: '14px', border: '1px dashed', borderColor: dragging ? 'primary.main' : 'line.frame', borderRadius: '8px',
              fontSize: 12, color: 'text.secondary', textAlign: 'center', lineHeight: 1.5, cursor: 'pointer',
            }}
          >
            Drop files or a folder here<br />CSV · Parquet · JSONL · images · ZIP
          </Box>
        )}
        footerSx={{ borderTop: 0, p: 0, m: 'auto 12px 14px' }}
      />
      {dataset && (
        <PageHeading
          title={dataset.title || dataset.name}
          subtitle={subtitle}
          beside={versionList.length > 0 && (
            <Box component="label" sx={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: 12, ml: '10px' }}>
              Version
              <SelectBox dense value={version} onChange={(e) => setPicked({ id, version: e.target.value })}>
                {versionList.map((v) => <option key={v.version} value={v.version}>{v.is_current ? `${v.version} (current)` : v.version}</option>)}
              </SelectBox>
            </Box>
          )}
        >
          <SegmentedControl variant="pill" ariaLabel="Section" value={view} onChange={setView} options={VIEWS} sx={viewSx} />
          <Can action="write" what="delete a dataset version"><ActionButton icon={DeleteOutlineOutlined} label="Delete…" color="error" onClick={removeVersion}/></Can>
          <Button variant="contained" disabled={!target} onClick={useInPipeline} sx={{ height: 28, px: '14px', fontSize: 13, fontWeight: 600, whiteSpace: 'nowrap', flexShrink: 0 }}>Use in Pipeline</Button>
        </PageHeading>
      )}
      {(list.loading || progress !== null) && (
        <LinearProgress variant={progress ? 'determinate' : 'indeterminate'} value={Math.round((progress || 0) * 100)} />
      )}
      <LineageStrip uri={versionPath} label={dataset?.title || dataset?.name} />
      {dataset?.path && <DependantsNote uri={dataset.path} />}
      {message && <Alert severity={message.severity} onClose={() => setMessage(null)}>{message.text}</Alert>}
      {list.error && <Alert severity="error">{`Could not list datasets: ${list.error}`}</Alert>}
      {dataset && view === 'statistics' && (
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
          <DatasetStatistics stats={stats.data} quality={quality.data} summary={s}
                             onOpenCheck={() => navigate(`/datasets/${encodeURIComponent(id)}?tab=quality`)} />
          {profiled && <ProfilePanels profile={profile.data} loading={profile.loading} error={profile.error} datasetId={id} version={version} onTargetChange={targetChanged} />}
        </Box>
      )}
      {dataset && view === 'preview' && s && (
        <SamplesTab key={`${id}|${version}`} datasetId={id} version={version} classes={stats.data?.classes || []} isMedia={['image', 'video'].includes(s.modality)} modality={s.modality}
          hasSynthetic={(s?.produced_by?.synthetic_rows || 0) > 0} />
      )}
      {dataset && view === 'versions' && (
        <VersionsTab versions={versionList} selected={version} onSelect={(v) => setPicked({ id, version: v })} diff={diff.data} unit={unit} />
      )}
    </Box>
  );
}
