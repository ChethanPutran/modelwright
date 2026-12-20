// One data pipeline (redesign screen "DataPipeline"): its graph (or the steps as a list, or the YAML), the selected
// step's settings and output, a sampled before/after preview at that step, and Build Dataset.
import { useEffect, useState } from 'react';
import { Alert, Box, Button, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow } from '@mui/material';
import { useParams } from 'react-router-dom';
import { PageHeading, fullBleedSx } from '../../components/ui';
import SegmentedControl from '../../components/ui/SegmentedControl.jsx';
import CodeBlock from '../../components/ui/CodeBlock.jsx';
import { errorText, runAction } from '../../utils/plannedAction';
import * as api from './api';
import DataGraph from './DataGraph.jsx';
import StepInspector from './StepInspector.jsx';
import PreviewPane from './PreviewPane.jsx';
import Can from '../../components/ui/Can.jsx';

// DataPreviewRequest.sample_rows: the contract's default.
const SAMPLE_ROWS = 200;
const VIEWS = [{ id: 'graph', label: 'Graph' }, { id: 'steps', label: 'Steps' }, { id: 'yaml', label: 'YAML' }];

function StepsTable({ pipeline, specs, onSelect }) {
  return (
    <Table size="small" aria-label="Steps">
      <TableHead><TableRow><TableCell>Step</TableCell><TableCell>Type</TableCell><TableCell>Category</TableCell><TableCell align="right">Rows in</TableCell><TableCell align="right">Rows out</TableCell></TableRow></TableHead>
      <TableBody>
        {pipeline.document.nodes.map((n) => {
          const spec = specs.find((s) => s.id === n.step);
          const s = pipeline.node_stats?.[n.id];
          return (
            <TableRow key={n.id} hover onClick={() => onSelect(n.id)} sx={{ cursor: 'pointer' }}>
              <TableCell>{n.title}</TableCell>
              <TableCell>{spec?.name || n.step}</TableCell>
              <TableCell sx={{ textTransform: 'capitalize' }}>{spec?.category}</TableCell>
              <TableCell align="right">{s?.rows_in?.toLocaleString() ?? '—'}</TableCell>
              <TableCell align="right">{s?.outputs || s?.rows_out?.toLocaleString() || '—'}</TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}

export default function DataPipelineEditor() {
  const { id } = useParams();
  const [specs, setSpecs] = useState([]);
  const [pipeline, setPipeline] = useState(null);
  const [summary, setSummary] = useState(null);
  const [datasets, setDatasets] = useState([]);
  const [view, setView] = useState('graph');
  const [yaml, setYaml] = useState(null);
  const [selectedId, setSelectedId] = useState(null);
  const [preview, setPreview] = useState(null);
  const [dirty, setDirty] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState(null);

  useEffect(() => {
    let cancelled = false;
    api.listSteps().then((s) => { if (!cancelled) setSpecs(Array.isArray(s) ? s : []); })
      .catch((e) => !cancelled && setNotice({ severity: 'error', text: errorText(e) }));
    api.getDataPipeline(id).then((p) => {
      if (cancelled) return;
      setPipeline(p);
      // The last preview run on the pipeline is cached with it; it shows until a new one runs.
      if (p?.latest_preview) setPreview((cur) => cur ?? p.latest_preview);
      // Open on the step of the cached preview, else the last step.
      setSelectedId((cur) => cur ?? p?.latest_preview?.node_id ?? p?.document?.nodes?.[p.document.nodes.length - 1]?.id ?? null);
    }).catch((e) => !cancelled && setNotice({ severity: 'error', text: errorText(e) }));
    api.listDataPipelines().then((list) => { if (!cancelled) setSummary((list || []).find((p) => p.id === id) || null); }).catch(() => {});
    api.listDatasets().then((d) => { if (!cancelled) setDatasets(Array.isArray(d) ? d : []); }).catch(() => {});
    return () => { cancelled = true; };
  }, [id]);

  useEffect(() => {
    if (view !== 'yaml') return undefined;
    let cancelled = false;
    api.getYaml(id).then((y) => { if (!cancelled) setYaml(y); })
      .catch((e) => !cancelled && setYaml({ text: `# ${errorText(e)}` }));
    return () => { cancelled = true; };
  }, [view, id]);

  const nodes = pipeline?.document?.nodes || [];
  const node = nodes.find((n) => n.id === selectedId) || null;
  const spec = node ? specs.find((s) => s.id === node.step) : null;
  const stats = { ...(pipeline?.node_stats || {}), ...(preview?.node_stats || {}) };

  const changeNode = (next) => {
    setPipeline({ ...pipeline, document: { ...pipeline.document, nodes: nodes.map((n) => (n.id === next.id ? next : n)) } });
    setDirty(true);
  };

  const runPreview = async () => {
    if (!node) return;
    setBusy(true);
    setNotice(null);
    try {
      const result = await api.runPreview(id, node.id, SAMPLE_ROWS);
      setPreview(result);
    } catch (e) {
      setNotice({ severity: 'error', text: errorText(e) });
    } finally {
      setBusy(false);
    }
  };

  const act = async (call, onData) => {
    setBusy(true);
    const outcome = await runAction(call);
    setBusy(false);
    if (outcome.data) onData(outcome.data);
    else setNotice(outcome);
  };
  const save = () => act(() => api.saveDataPipeline(pipeline), (saved) => { setPipeline(saved); setDirty(false); setNotice({ severity: 'success', text: 'Saved.' }); });
  const build = () => act(() => api.buildDataset(id), (job) => setNotice({ severity: 'success', text: `Build started (job ${job.job_id}). Follow it in Active Jobs.` }));

  const optionsFor = (field) => (!field.options && field.key === 'dataset_id' ? datasets.map((d) => ({ value: d.id, label: d.name })) : null);
  const diagnostics = (preview?.diagnostics || []).filter((d) => !d.node_id || d.node_id === node?.id);
  const previewNode = preview && nodes.find((n) => n.id === preview.node_id);

  const subtitle = `Data pipeline${summary?.output_dataset_name ? ` · writes dataset ${summary.output_dataset_name}` : ''}`;
  return (
    <Box sx={{ ...fullBleedSx, flexDirection: 'column' }}>
      <PageHeading title={pipeline?.name || 'Data pipeline'} subtitle={pipeline ? subtitle : undefined}>
        <SegmentedControl variant="pill" ariaLabel="View" value={view} options={VIEWS} onChange={setView} />
        {dirty && <Can action="write" what="save a data pipeline"><Button variant="outlined" onClick={save} disabled={busy}>Save</Button></Can>}
        <Can action="write" what="preview a data pipeline"><Button variant="outlined" onClick={runPreview} disabled={busy || !node}>{`Preview ${SAMPLE_ROWS} rows`}</Button></Can>
        <Can action="write" what="build a dataset"><Button variant="contained" onClick={build} disabled={busy || !pipeline}>Build Dataset</Button></Can>
      </PageHeading>

      {!pipeline && !notice && <LinearProgress />}
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)} sx={{ borderRadius: 0 }}>{notice.text}</Alert>}

      {pipeline && (
        <>
          {view === 'graph' && <DataGraph document={pipeline.document} specs={specs} stats={stats} selectedId={selectedId} onSelect={setSelectedId} />}
          {view === 'steps' && (
            <Box sx={{ flexGrow: 1, overflow: 'auto' }}>
              <StepsTable pipeline={{ ...pipeline, node_stats: stats }} specs={specs} onSelect={setSelectedId} />
            </Box>
          )}
          {view === 'yaml' && (
            <Box sx={{ flexGrow: 1, overflow: 'auto', p: '14px 16px' }}>
              <CodeBlock code={yaml ? yaml.text : 'Loading…'} sx={{ minHeight: 200 }} />
            </Box>
          )}
          {preview && <PreviewPane pipelineId={id} preview={preview} nodeTitle={previewNode?.title || preview.node_id} />}
          <StepInspector node={node} spec={spec} stats={stats[node?.id]} diagnostics={diagnostics} onChange={changeNode} optionsFor={optionsFor} />
        </>
      )}
    </Box>
  );
}
