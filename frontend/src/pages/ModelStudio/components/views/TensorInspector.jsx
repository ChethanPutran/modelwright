// Tensor inspector (d21 "TensorInspector"): run one batch of a dataset through the graph and inspect every module's
// output and parameter statistics. It opens on the latest inspection. Data: GET/POST .../inspections, GET one
// inspection, GET /datasets (the first dataset when the graph has no inspection yet).
import { useMemo, useRef, useState } from 'react';
import { Alert, Box, Button, CircularProgress } from '@mui/material';
import { useTheme } from '@mui/material/styles';
import ViewFrame from '../../../../components/ui/ViewFrame';
import InspectorPane from '../../../../components/ui/InspectorPane';
import { MONO_STACK } from '../../../../components/Theme';
import GraphPreview from './GraphPreview.jsx';
import TensorStatsPanel, { TensorStatsHeader } from './TensorStatsPanel.jsx';
import { KIND_COLOUR, definitionView } from './graphView.js';
import { errorText, shapeText, useLoad } from './viewUtils.js';
import { getDatasets, getInspection, listInspections, startInspection } from '../../api.js';
import { mainDefinitionName, parseEndpoint } from '../../mgirOps.js';
import Can from '../../../../components/ui/Can.jsx';

const POLL_MS = 1000;
const LIVE = new Set(['queued', 'running']);
const NODE_W = 170;
const NODE_H = 52;
const LAB = { fontSize: 11, color: 'text.secondary', lineHeight: 'normal' };

/** The inspected modules at their positions, with the measured shapes on the edges between them. */
function InspectBoard({ nodes, edges, selected, onSelect }) {
  const theme = useTheme();
  const at = (k) => nodes[k]?.position;
  return (
    <>
      <Box component="svg" aria-hidden="true" sx={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}>
        {edges.map((e) => {
          const A = at(e.src);
          const B = at(e.dst);
          if (!A || !B) return null;
          let d;
          let x1;
          let y1;
          let x2;
          let y2;
          if (A[1] === B[1]) {
            const right = B[0] > A[0];
            x1 = right ? A[0] + NODE_W : A[0];
            x2 = right ? B[0] : B[0] + NODE_W;
            y1 = A[1] + 26;
            y2 = y1;
            d = `M${x1} ${y1} L${x2} ${y2}`;
          } else {
            x1 = A[0] + NODE_W / 2;
            y1 = A[1] + NODE_H;
            x2 = B[0] + NODE_W / 2;
            y2 = B[1];
            d = `M${x1} ${y1} C${x1} ${(y1 + y2) / 2} ${x2} ${(y1 + y2) / 2} ${x2} ${y2}`;
          }
          const text = `[${e.shape.join(',')}]`;
          const tx = (x1 + x2) / 2;
          const ty = (y1 + y2) / 2 + 4;
          const rw = text.length * 6 + 10;
          return (
            <g key={`${e.src}->${e.dst}`}>
              <path d={d} fill="none" stroke={theme.palette.graph.lineNumber} strokeWidth="1.6" />
              <rect x={tx - rw / 2} y={ty - 12} width={rw} height="16" rx="4" fill={theme.palette.background.paper} stroke={theme.palette.divider} />
              <text x={tx} y={ty} textAnchor="middle" fontSize="10" fill={theme.palette.text.primary} fontFamily={MONO_STACK}>{text}</text>
            </g>
          );
        })}
      </Box>
      {Object.entries(nodes).map(([k, n]) => (
        <Box
          key={k}
          onClick={() => onSelect(k)}
          sx={{
            position: 'absolute', left: n.position[0], top: n.position[1], width: NODE_W, boxSizing: 'border-box', cursor: 'pointer',
            border: k === selected ? '2px solid' : '1px solid', borderColor: k === selected ? 'primary.main' : 'graph.control', borderRadius: '10px',
            bgcolor: 'background.paper', boxShadow: '0 1px 3px rgba(0,0,0,0.08)', p: '8px 10px', display: 'flex', flexDirection: 'column', gap: '2px', fontSize: 12,
          }}
        >
          <Box sx={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <Box component="span" sx={{ width: 8, height: 8, borderRadius: '2px', bgcolor: KIND_COLOUR[n.category] || 'primary.main' }} />
            <Box component="span" sx={{ fontWeight: 600, lineHeight: 'normal' }}>{n.label || k}</Box>
          </Box>
          <Box component="span" sx={LAB}>{n.detail || shapeText(n.output?.shape)}</Box>
        </Box>
      ))}
    </>
  );
}

export default function TensorInspector({ onClose, pkg, graphId, catalog, report, selection, onTrain }) {
  const latest = useLoad(() => listInspections(graphId), graphId);
  const datasets = useLoad(getDatasets, 'datasets');
  const [run, setRun] = useState({ inspection: null, error: null, running: false });
  const [picked, setPicked] = useState(null);
  const [tab, setTab] = useState('output');
  const timer = useRef(null);

  const list = Array.isArray(datasets.data) ? datasets.data : datasets.data?.datasets || [];
  const inspection = run.inspection || (Array.isArray(latest.data) ? latest.data[0] : null) || null;
  const nodes = useMemo(() => inspection?.nodes || {}, [inspection]);
  // The selected module: the one picked, else the studio's selection, else the first attention module.
  const nodeId = [picked, selection].find((k) => k && nodes[k])
    || Object.keys(nodes).find((k) => nodes[k].has_attention) || Object.keys(nodes)[0] || null;
  const placed = Object.keys(nodes).length > 0 && Object.values(nodes).every((n) => Array.isArray(n.position));

  const defName = mainDefinitionName(pkg);
  const view = useMemo(() => {
    if (placed) return null;
    const v = definitionView(pkg, defName, { catalog, report, decorate: (k) => (k === nodeId ? { tone: 'selected' } : null) });
    // After a batch, edges show the measured output shape of their source node.
    v.edges = v.edges.map((e) => {
      const out = nodes[parseEndpoint(e.src)?.node]?.output;
      return out ? { ...e, label: shapeText(out.shape) } : e;
    });
    return v;
  }, [placed, pkg, defName, catalog, report, nodeId, nodes]);

  const poll = (id) => {
    getInspection(graphId, id)
      .then((i) => {
        setRun((r) => ({ ...r, inspection: i, running: LIVE.has(i.status) }));
        if (LIVE.has(i.status)) timer.current = setTimeout(() => poll(id), POLL_MS);
      })
      .catch((err) => setRun((r) => ({ ...r, running: false, error: errorText(err) })));
  };

  // Another batch with the settings of the shown inspection (or the first dataset when there is none yet).
  const start = () => {
    clearTimeout(timer.current);
    setRun({ inspection: null, error: null, running: true });
    startInspection(graphId, {
      revision: null, dataset_id: inspection?.dataset_id || list[0]?.id, split: inspection?.split ?? null,
      batch_size: inspection?.batch_size || 8, checkpoint: null, seed: 42,
    })
      .then((r) => {
        poll(r.job_id);
      })
      .catch((err) => setRun({ inspection: null, error: errorText(err), running: false }));
  };

  const status = inspection?.status;
  const subtitle = inspection
    ? `${inspection.revision_number ? `rev ${inspection.revision_number} · ` : ''}one batch of ${inspection.batch_size} from ${inspection.dataset_name || inspection.dataset_id}${inspection.split ? ` / ${inspection.split}` : ''}`
    : 'Tensor inspector · run one batch through the graph';
  return (
    <ViewFrame
      screen
      onClose={() => { clearTimeout(timer.current); onClose?.(); }}
      title={pkg.name}
      subtitle={subtitle}
      actions={
        <>
          {status && (
            <Box component="span" sx={{ fontSize: 12, whiteSpace: 'nowrap', lineHeight: 'normal' }}>
              <Box component="span" sx={{ display: 'inline-block', width: 7, height: 7, borderRadius: '50%', mr: '5px', verticalAlign: '1px', bgcolor: status === 'completed' ? 'success.main' : status === 'failed' ? 'error.main' : 'warning.main' }} />
              {status === 'completed' ? `Batch ran${inspection.duration_ms != null ? ` · ${inspection.duration_ms} ms` : ''}` : status}
            </Box>
          )}
          <Can action="write" what="run a batch"><Button
            variant="outlined"
            onClick={start}
            disabled={run.running || !(inspection?.dataset_id || list.length)}
            startIcon={run.running ? <CircularProgress size={14} color="inherit" /> : null}
            sx={{ whiteSpace: 'nowrap', flexShrink: 0 }}
          >
            Run One Batch
          </Button></Can>
          <Can action="write" what="add a training step"><Button variant="contained" disabled={!onTrain} onClick={() => onTrain?.()} sx={{ px: '14px', flexShrink: 0 }}>Train</Button></Can>
        </>
      }
    >
      <Box sx={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column' }}>
        {(run.error || inspection?.error) && <Alert severity="error" sx={{ borderRadius: 0 }}>{run.error || inspection.error}</Alert>}
        <Box
          sx={{
            flex: 1, minHeight: 0, position: 'relative', overflow: 'hidden', bgcolor: 'background.canvas',
            backgroundImage: (t) => `radial-gradient(${t.palette.graph.diffDot} 1px, transparent 1px)`, backgroundSize: '18px 18px',
          }}
        >
          {placed
            ? <InspectBoard nodes={nodes} edges={inspection.edges || []} selected={nodeId} onSelect={setPicked} />
            : <GraphPreview nodes={view.nodes} edges={view.edges} onNodeClick={setPicked} />}
        </Box>
      </Box>
      {/* The statistics panel runs the window's full height, its header level with the toolbar, as the design draws it. */}
      <InspectorPane width={310} header={<TensorStatsHeader node={nodes[nodeId]} nodeId={nodeId} tab={tab} onTab={setTab} />} bodySx={{ p: 0 }}>
        <TensorStatsPanel graphId={graphId} inspection={inspection} nodeId={nodeId} tab={tab} />
      </InspectorPane>
    </ViewFrame>
  );
}
