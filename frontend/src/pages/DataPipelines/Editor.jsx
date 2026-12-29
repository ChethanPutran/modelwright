// One data pipeline (redesign screen "DataPipeline"): its graph (or the steps as a list, the YAML, or the code for its framework), the selected
// step's settings and output, a sampled before/after preview at that step, and Build Dataset.
import { useEffect, useRef, useState } from 'react';
import { Alert, Box, Button, Checkbox, FormControlLabel, LinearProgress, MenuItem, Select, Table, TableBody, TableCell, TableHead, TableRow, Tooltip } from '@mui/material';
import { useParams } from 'react-router-dom';
import RowName from '../../components/ui/RowName';
import { PageHeading, PaletteSheet, fullBleedSx } from '../../components/ui';
import SegmentedControl from '../../components/ui/SegmentedControl.jsx';
import CodeBlock from '../../components/ui/CodeBlock.jsx';
import { errorText, runAction } from '../../utils/plannedAction';
import { centredPosition } from '../../utils/alignGuides';
import * as api from './api';
import DataGraph from './DataGraph.jsx';
import StepInspector from './StepInspector.jsx';
import PreviewPane from './PreviewPane.jsx';
import StepPalette from './StepPalette.jsx';
import { connectionProblem, streamKinds } from './modalities.js';
import ColumnField from './ColumnFields.jsx';
import Can from '../../components/ui/Can.jsx';
import { listGenerators } from '../DataGenerators/api';
import GeneratorRevisionField from './GeneratorRevisionField.jsx';

// DataPreviewRequest.sample_rows: the contract's default.
const SAMPLE_ROWS = 200;
const DEFAULT_FRAMEWORK = 'python';
const VIEWS = [{ id: 'graph', label: 'Graph' }, { id: 'steps', label: 'Steps' }, { id: 'yaml', label: 'YAML' }, { id: 'code', label: 'Code' }];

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
              <TableCell><RowName onClick={() => onSelect(n.id)}>{n.title}</RowName></TableCell>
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

const framework0 = (document) => document.framework || DEFAULT_FRAMEWORK;
// What decides the columns reaching a node: the steps upstream of it (their settings and wiring) and the framework.
function upstreamOf(document, nodeId) {
  const edges = document.edges || [];
  const found = new Set();
  const stack = [nodeId];
  while (stack.length) {
    const cur = stack.pop();
    edges.filter((e) => e.target === cur && !found.has(e.source)).forEach((e) => { found.add(e.source); stack.push(e.source); });
  }
  return [(document.nodes || []).filter((n) => found.has(n.id)).map((n) => [n.id, n.step, n.settings]), edges];
}

export default function DataPipelineEditor() {
  const { id } = useParams();
  const [specs, setSpecs] = useState([]);
  const [pipeline, setPipeline] = useState(null);
  const [summary, setSummary] = useState(null);
  const [datasets, setDatasets] = useState([]);
  const [generators, setGenerators] = useState([]);
  const [frameworks, setFrameworks] = useState([]);
  const [view, setView] = useState('graph');
  const [yaml, setYaml] = useState(null);
  const [code, setCode] = useState(null);
  const centerRef = useRef(null);
  const [selectedId, setSelectedId] = useState(null);
  const [preview, setPreview] = useState(null);
  const [dirty, setDirty] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState(null);
  const [inputColumns, setInputColumns] = useState({ key: null, columns: [], message: null });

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
    api.listFrameworks().then((f) => { if (!cancelled) setFrameworks(Array.isArray(f) ? f : []); }).catch(() => {});
    api.listDataPipelines().then((list) => { if (!cancelled) setSummary((list || []).find((p) => p.id === id) || null); }).catch(() => {});
    api.listDatasets().then((d) => { if (!cancelled) setDatasets(Array.isArray(d) ? d : []); }).catch(() => {});
    listGenerators().then((g) => { if (!cancelled) setGenerators(Array.isArray(g) ? g : []); }).catch(() => {});
    return () => { cancelled = true; };
  }, [id]);

  useEffect(() => {
    if (view !== 'yaml') return undefined;
    let cancelled = false;
    api.getYaml(id).then((y) => { if (!cancelled) setYaml(y); })
      .catch((e) => !cancelled && setYaml({ text: `# ${errorText(e)}` }));
    return () => { cancelled = true; };
  }, [view, id]);

  // The Code tab shows the pipeline as edited (saved or not) for its framework; asked again after a short pause.
  const codeKey = view === 'code' && pipeline ? JSON.stringify([pipeline.name, pipeline.document]) : null;
  useEffect(() => {
    if (!codeKey) return undefined;
    let cancelled = false;
    const [name, document] = JSON.parse(codeKey);
    const timer = setTimeout(() => {
      api.getCode(name, document).then((c) => { if (!cancelled) setCode({ key: codeKey, text: c.text }); })
        .catch((e) => !cancelled && setCode({ key: codeKey, text: `# ${errorText(e)}` }));
    }, 300);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [codeKey]);

  const nodes = pipeline?.document?.nodes || [];
  const node = nodes.find((n) => n.id === selectedId) || null;
  const spec = node ? specs.find((s) => s.id === node.step) : null;
  const stats = { ...(pipeline?.node_stats || {}), ...(preview?.node_stats || {}) };

  // The columns reaching the selected step: asked again (after a short pause) when a step upstream of it changes.
  const wantsColumns = Boolean(spec?.fields?.some((f) => f.columns));
  const document = pipeline?.document;
  const columnsKey = wantsColumns && document ? JSON.stringify([node.id, framework0(document), upstreamOf(document, node.id)]) : null;
  useEffect(() => {
    if (!columnsKey) return undefined;
    let cancelled = false;
    const timer = setTimeout(() => {
      api.listInputColumns(document, node.id)
        .then((r) => { if (!cancelled) setInputColumns({ key: columnsKey, columns: r.columns || [], message: r.message }); })
        .catch((e) => { if (!cancelled) setInputColumns({ key: columnsKey, columns: [], message: errorText(e) }); });
    }, 500);
    return () => { cancelled = true; clearTimeout(timer); };
    // `document` and `node` are read through columnsKey: only an upstream change should ask again.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [columnsKey]);
  const fresh = inputColumns.key === columnsKey;
  const pickedGenerator = node?.step === 'generator' ? generators.find((g) => g.id === node.settings?.generator_id) : null;
  const renderField = (field, value, onChange) => {
    if (wantsColumns && field.columns) {
      return (
        <ColumnField field={field} value={value} onChange={onChange} columns={fresh ? inputColumns.columns : []}
          message={fresh ? inputColumns.message : 'Looking up the columns…'} />
      );
    }
    if (node?.step === 'generator' && field.key === 'revision') {
      return <GeneratorRevisionField field={field} value={value} onChange={onChange} generator={pickedGenerator} />;
    }
    return null;
  };

  const framework = pipeline?.document?.framework || DEFAULT_FRAMEWORK;
  const edit = (patch) => {
    setPipeline((cur) => ({ ...cur, document: { ...cur.document, ...patch(cur.document) } }));
    setDirty(true);
  };
  const changeNode = (next) => {
    const before = nodes.find((n) => n.id === next.id);
    // Picking a generator pins its current revision, so a later edit of the generator does not change this pipeline.
    if (next.step === 'generator' && next.settings?.generator_id !== before?.settings?.generator_id) {
      const picked = generators.find((g) => g.id === next.settings.generator_id);
      if (picked) next = { ...next, settings: { ...next.settings, revision: picked.revision } };
    }
    edit((d) => ({ nodes: d.nodes.map((n) => (n.id === next.id ? next : n)) }));
  };
  const changeFramework = (value) => edit(() => ({ framework: value }));
  // A framework that can run consecutive steps as one plan (Spark) offers it for builds (document.fuse).
  const fuses = frameworks.find((f) => f.value === framework)?.fuses;

  // Palette and canvas edits: add a step (dropped at a position, or placed in the next free slot), move, connect, remove.
  const addStep = (stepId, position) => {
    const step = specs.find((s) => s.id === stepId);
    if (!step || step.disabled) return;
    let n = 1;
    while (nodes.some((x) => x.id === `${stepId}-${n}`)) n += 1;
    const id = `${stepId}-${n}`;
    const defaults = Object.fromEntries((step.fields || []).filter((f) => f.default !== undefined).map((f) => [f.key, f.default]));
    // A table source writes a table: Write dataset defaults to CSV there (its own default, an image folder, fits images).
    if (stepId === 'write_dataset' && nodes.some((x) => x.step === 'table_file') && !nodes.some((x) => x.step === 'image_folder')) defaults.format = 'csv';
    // From the palette's Add button a step goes to the middle of what the canvas shows, else the next free slot.
    const centre = position ? null : centerRef.current?.();
    const slot = centre ? centredPosition(centre, nodes.map((x) => ({ position: x.position || { x: 0, y: 0 } })), { w: 142, h: 76 }) : { x: 40 + 190 * (nodes.length % 4), y: 40 + 130 * Math.floor(nodes.length / 4) };
    const added = { id, step: stepId, title: step.name, summary: null, settings: defaults, position: position || slot };
    edit((d) => ({ nodes: [...d.nodes, added] }));
    setSelectedId(id);
  };
  const moveNode = (id, position) => edit((d) => ({ nodes: d.nodes.map((x) => (x.id === id ? { ...x, position } : x)) }));
  const connect = (source, target) => {
    if (source === target || (pipeline.document.edges || []).some((e) => e.source === source && e.target === target)) return;
    const problem = connectionProblem(pipeline.document, specs, source, target);
    if (problem) {
      setNotice({ severity: 'warning', text: problem });
      return;
    }
    edit((d) => ({ edges: [...(d.edges || []), { source, target }] }));
  };
  const remove = (nodeIds, edgePairs) => {
    edit((d) => ({
      nodes: d.nodes.filter((x) => !nodeIds.includes(x.id)),
      edges: (d.edges || []).filter((e) => !nodeIds.includes(e.source) && !nodeIds.includes(e.target)
        && !edgePairs.some(([s, t]) => s === e.source && t === e.target)),
    }));
    if (nodeIds.includes(selectedId)) setSelectedId(null);
  };

  const runPreview = async () => {
    if (!node) return;
    setBusy(true);
    setNotice(null);
    try {
      // The server runs the saved pipeline, so unsaved edits are saved first.
      if (dirty) {
        setPipeline(await api.saveDataPipeline(pipeline));
        setDirty(false);
      }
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
  const build = () => act(async () => {
    if (dirty) {
      setPipeline(await api.saveDataPipeline(pipeline));
      setDirty(false);
    }
    return api.buildDataset(id);
  }, (job) => setNotice({ severity: 'success', text: `Build started (job ${job.job_id}). Follow it in Active Jobs.` }));

  const optionsFor = (field) => {
    if (field.options) return null;
    if (field.key === 'dataset_id') return datasets.map((d) => ({ value: d.id, label: [d.name, d.kind_short_label || d.kind, d.version].filter(Boolean).join(' · ') }));
    if (field.key === 'generator_id') return generators.map((g) => ({ value: g.id, label: `${g.name} · ${g.modality} · r${g.revision}` }));
    return null;
  };
  // A source that reads an uploaded dataset shows the dataset's name, not its id.
  const namedDocument = !pipeline ? null : {
    ...pipeline.document,
    nodes: pipeline.document.nodes.map((n) => {
      const generator = n.step === 'generator' && generators.find((g) => g.id === n.settings?.generator_id);
      if (generator) {
        const rows = n.settings?.mode === 'latest_dataset' ? 'newest dataset' : `${Number(n.settings?.rows || 0).toLocaleString()} rows`;
        return { ...n, summary: `${generator.name} · ${n.settings?.revision ? `r${n.settings.revision}` : 'latest'} · ${rows}` };
      }
      const picked = datasets.find((d) => d.id === n.settings?.dataset_id && !n.settings?.path);
      return picked ? { ...n, summary: [picked.name, picked.version].filter(Boolean).join(' · ') } : n;
    }),
  };
  const diagnostics = (preview?.diagnostics || []).filter((d) => !d.node_id || d.node_id === node?.id);
  const previewNode = preview && nodes.find((n) => n.id === preview.node_id);

  const subtitle = `Data pipeline${summary?.output_dataset_name ? ` · writes dataset ${summary.output_dataset_name}` : ''}`;
  return (
    <Box sx={{ ...fullBleedSx, flexDirection: 'column' }}>
      <PageHeading wrap title={pipeline?.name || 'Data pipeline'} subtitle={pipeline ? subtitle : undefined}>
        {pipeline && frameworks.length > 0 && (
          <Select size="small" value={framework} onChange={(e) => changeFramework(e.target.value)} disabled={busy}
            inputProps={{ 'aria-label': 'Framework' }} renderValue={(v) => `Framework: ${frameworks.find((f) => f.value === v)?.label || v}`}
            sx={{ fontSize: 12, height: 30, maxWidth: 150, minWidth: 0 }}>
            {frameworks.map((f) => (
              <MenuItem key={f.value} value={f.value} disabled={f.disabled} sx={{ fontSize: 12 }}>
                {f.label}{f.disabled && f.note ? ` (${f.note.toLowerCase()})` : ''}
              </MenuItem>
            ))}
          </Select>
        )}
        {pipeline && fuses && (
          <Tooltip title="Builds run consecutive steps as one plan: rows enter the framework once. The steps before the last of each run show no row counts.">
            <FormControlLabel sx={{ mr: 0, whiteSpace: 'nowrap', '& .MuiFormControlLabel-label': { fontSize: 12 } }} label="One plan"
              control={<Checkbox size="small" checked={Boolean(pipeline.document.fuse)} disabled={busy}
                onChange={(e) => edit(() => ({ fuse: e.target.checked }))} />} />
          </Tooltip>
        )}
        <SegmentedControl variant="pill" ariaLabel="View" value={view} options={VIEWS} onChange={setView} />
        {dirty && <Can action="write" what="save a data pipeline"><Button variant="outlined" onClick={save} disabled={busy} sx={{ whiteSpace: 'nowrap', flexShrink: 0 }}>Save</Button></Can>}
        <Can action="write" what="preview a data pipeline"><Button variant="outlined" onClick={runPreview} disabled={busy || !node} sx={{ whiteSpace: 'nowrap', flexShrink: 0 }}>{`Preview ${SAMPLE_ROWS} rows`}</Button></Can>
        <Can action="write" what="build a dataset"><Button variant="contained" onClick={build} disabled={busy || !pipeline} sx={{ whiteSpace: 'nowrap', flexShrink: 0 }}>Build Dataset</Button></Can>
      </PageHeading>

      {!pipeline && !notice && <LinearProgress />}
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)} sx={{ borderRadius: 0 }}>{notice.text}</Alert>}

      {pipeline && (
        <>
          {view === 'graph' && (
            <Box sx={{ flexGrow: 1, display: 'flex', flexDirection: { xs: 'column', md: 'row' }, minHeight: 0 }}>
              <PaletteSheet label="Add a step…">
                {(close) => <StepPalette specs={specs} onAdd={(step) => { close(); addStep(step); }} given={node ? streamKinds(pipeline.document, specs).get(node.id) : null} givenBy={node?.title} />}
              </PaletteSheet>
              <DataGraph centerRef={centerRef} document={namedDocument} specs={specs} stats={stats} selectedId={selectedId} onSelect={setSelectedId}
                onAddAt={addStep} onMove={moveNode} onConnect={connect} onRemove={remove} />
            </Box>
          )}
          {view === 'steps' && (
            <Box sx={{ flexGrow: 1, overflow: 'auto' }}>
              <StepsTable pipeline={{ ...pipeline, node_stats: stats }} specs={specs} onSelect={setSelectedId} />
            </Box>
          )}
          {view === 'yaml' && (
            <Box sx={{ flexGrow: 1, overflow: 'auto', p: '14px 16px' }}>
              <CodeBlock code={yaml ? yaml.text : 'Loading…'} language="yaml" sx={{ minHeight: 200 }} />
            </Box>
          )}
          {view === 'code' && (
            <Box sx={{ flexGrow: 1, overflow: 'auto', p: '14px 16px' }}>
              <CodeBlock code={code ? code.text : 'Loading…'} language="python" sx={{ minHeight: 200, opacity: code?.key === codeKey ? 1 : 0.6 }} />
            </Box>
          )}
          {preview && <PreviewPane pipelineId={id} preview={preview} nodeTitle={previewNode?.title || preview.node_id} problems={(preview.diagnostics || []).map((d) => ({ ...d, title: nodes.find((x) => x.id === d.node_id)?.title || d.node_id }))} />}
          <StepInspector node={node} spec={spec} stats={stats[node?.id]} diagnostics={diagnostics} onChange={changeNode} optionsFor={optionsFor} renderField={renderField}
            framework={framework} frameworks={frameworks} onRemove={node ? () => remove([node.id], []) : null} />
        </>
      )}
    </Box>
  );
}
