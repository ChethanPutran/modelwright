// The data pipeline's graph, editable: step cards on a dotted canvas that you drag to move, connect by dragging from a
// step's right port to another's left port, and delete with the Delete key. Steps are dragged in from the palette.
// Each card shows the backend's one-line summary and the rows it produced in the last preview or build (node_stats).
// The document is owned by the screen: this component reports edits through the on* props.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Background, BackgroundVariant, Handle, NodeChangeset, Position, ReactFlow, ReactFlowProvider, useReactFlow, useViewport } from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { Box } from '@mui/material';
import { alpha } from '@mui/material/styles';
import DesignIcon from '../../components/ui/DesignIcon.jsx';
import LegendItem from '../../components/ui/LegendItem.jsx';
import AlignGuideLines from '../../components/ui/AlignGuideLines.jsx';
import CanvasZoomControls, { ZOOM_DURATION_MS } from '../../components/ui/CanvasZoomControls.jsx';

const FIT_VIEW = { maxZoom: 1, padding: '12%' };
import { droppedPosition, snapChanges } from '../../utils/alignGuides';
import { categoryColor, CATEGORY_COLOR } from './categories';
import { STEP_DRAG_TYPE } from './StepPalette.jsx';
import { inputLabels } from './inputOrder.js';

const W = 140;

const rowsText = (stats) => {
  if (!stats) return '';
  if (stats.outputs) return stats.outputs;
  return typeof stats.rows_out === 'number' ? `${stats.rows_out.toLocaleString()} rows` : '';
};

const capitalise = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const PORT = { width: 8, height: 8, border: '1.5px solid', borderColor: 'primary.main', bgcolor: 'background.paper' };

function StepCard({ data, selected }) {
  const { node, spec, stats } = data;
  const delta = stats?.delta;
  return (
    <Box
      sx={{
        width: W, borderRadius: '10px', bgcolor: 'background.paper', overflow: 'visible', fontSize: 12, lineHeight: 'normal',
        boxShadow: '0 1px 3px rgba(0,0,0,0.08)', border: selected ? '2px solid' : '1px solid',
        borderColor: selected ? 'primary.main' : 'control', boxSizing: 'content-box',
      }}
    >
      {spec?.category !== 'source' && <Handle type="target" position={Position.Left} style={{ width: 8, height: 8 }} aria-label="Input" />}
      <Box sx={{ display: 'flex', alignItems: 'center', gap: '6px', p: '7px 10px', borderBottom: 1, borderColor: 'graph.softLine' }}>
        <DesignIcon name={spec?.icon || 'datapipe'} size={13} color={categoryColor(spec?.category)} />
        <Box component="span" sx={{ fontWeight: 600 }}>{node.title}</Box>
      </Box>
      <Box sx={{ p: '6px 10px', color: 'text.secondary', lineHeight: 1.4, overflowWrap: 'anywhere' }}>{node.summary || spec?.name || node.step}</Box>
      <Box sx={{ display: 'flex', justifyContent: 'space-between', p: '4px 10px 7px', fontSize: 12 }}>
        <Box component="span" sx={{ color: 'text.secondary' }}>{rowsText(stats)}</Box>
        {typeof delta === 'number' && delta !== 0 && (
          <Box component="span" sx={{ color: delta > 0 ? 'success.main' : 'warning.main' }}>
            {`${delta > 0 ? '+' : '−'}${Math.abs(delta).toLocaleString()}`}
          </Box>
        )}
      </Box>
      {spec?.category !== 'output' && <Handle type="source" position={Position.Right} style={{ width: 8, height: 8 }} aria-label="Output" />}
    </Box>
  );
}

const nodeTypes = { step: StepCard };
const EDGE_LABEL_STYLE = { fontSize: 12, fontWeight: 600 };

// The alignment lines of a drag, over the canvas.
function GuidesLayer({ guides }) {
  return <AlignGuideLines guides={guides} viewport={useViewport()} />;
}

function Canvas({ document, specs, stats, selectedId, onSelect, onAddAt, onMove, onConnect, onRemove, readOnly, centerRef }) {
  const flow = useReactFlow();
  const [guides, setGuides] = useState([]);
  const heldRef = useRef(null); // where the guides hold the dragged card
  // The owner asks where the middle of the visible canvas is (in flow coordinates) to put a new step there.
  useEffect(() => {
    if (!centerRef) return undefined;
    const ref = centerRef;
    ref.current = () => {
      const rect = window.document.querySelector('[data-testid="data-graph"]')?.getBoundingClientRect();
      return rect ? flow.screenToFlowPosition({ x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 }) : null;
    };
    return () => { ref.current = null; };
  }, [centerRef, flow]);
  const toFlowNodes = useCallback(() => (document?.nodes || []).map((n) => ({
    id: n.id, type: 'step', position: { x: n.position?.x || 0, y: n.position?.y || 0 }, selected: n.id === selectedId,
    data: { node: n, spec: specs.find((s) => s.id === n.step), stats: stats?.[n.id] },
  })), [document, specs, stats, selectedId]);
  // Local copy so dragging is smooth; the document gets the position when the drag stops.
  const source = toFlowNodes();
  const [nodes, setNodes] = useState(source);
  const key = JSON.stringify(source.map((n) => [n.id, n.position, n.selected, n.data]));
  const [syncedKey, setSyncedKey] = useState(key);
  if (key !== syncedKey) { // the document changed: take it, keeping the measured sizes xyflow already has
    setSyncedKey(key);
    setNodes((cur) => source.map((n) => ({ ...n, measured: cur.find((c) => c.id === n.id)?.measured })));
  }
  // Edges into a step that tells its inputs apart (a Join) say which input they are.
  const edges = useMemo(() => {
    const labels = inputLabels(document, specs);
    return (document?.edges || []).map((e) => {
      const id = `${e.source}->${e.target}`;
      const label = labels.get(id);
      return { id, source: e.source, target: e.target, ...(label && { label, labelStyle: EDGE_LABEL_STYLE, labelBgPadding: [4, 2] }) };
    });
  }, [document, specs]);

  // Position changes of a drag snap onto the other cards' edges (guides shown); removals go through the owner instead.
  const onNodesChange = (changes) => {
    const snapped = snapChanges(changes.toArray().filter((c) => c.type !== 'remove'), nodes, flow.getZoom(), setGuides, heldRef);
    setNodes((cur) => new NodeChangeset(snapped).applyTo(cur));
  };

  const onDrop = (e) => {
    e.preventDefault();
    const step = e.dataTransfer.getData(STEP_DRAG_TYPE);
    if (step) onAddAt(step, flow.screenToFlowPosition({ x: e.clientX, y: e.clientY }));
  };

  return (
    <ReactFlow
      nodes={nodes}
      edges={edges}
      nodeTypes={nodeTypes}
      nodesDraggable={!readOnly}
      nodesConnectable={!readOnly}
      elementsSelectable
      onNodesChange={onNodesChange}
      onNodeClick={(_, n) => onSelect(n.id)}
      onPaneClick={() => onSelect(null)}
      onNodeDragStop={(_, n) => onMove(n.id, droppedPosition(n, heldRef))}
      onConnect={(c) => onConnect(c.source, c.target)}
      onNodesDelete={(deleted) => onRemove(deleted.map((n) => n.id), [])}
      onEdgesDelete={(deleted) => onRemove([], deleted.map((e) => [e.source, e.target]))}
      deleteKeyCode={readOnly ? null : ['Delete', 'Backspace']}
      onDragOver={(e) => { e.preventDefault(); e.dataTransfer.dropEffect = 'move'; }}
      onDrop={onDrop}
      fitView
      fitViewOptions={FIT_VIEW}
      minZoom={0.2}
      forceColorMode="light" // the cards and the canvas take their colours from the app theme; "dark" would paint over them
      proOptions={{ hideAttribution: true }}
    >
      <Background variant={BackgroundVariant.Dots} gap={18} size={1} />
      <GuidesLayer guides={guides} />
      <CanvasZoomControls
        onZoomIn={() => flow.zoomIn({ duration: ZOOM_DURATION_MS })}
        onZoomOut={() => flow.zoomOut({ duration: ZOOM_DURATION_MS })}
        onFit={() => flow.fitView({ ...FIT_VIEW, duration: ZOOM_DURATION_MS })}
      />
    </ReactFlow>
  );
}

export default function DataGraph({ specs, readOnly = false, ...props }) {
  const categories = [...new Set(specs.map((s) => s.category))];
  const empty = !(props.document?.nodes || []).length;
  return (
    <Box sx={{ flexGrow: 1, position: 'relative', minHeight: 0, overflow: 'hidden', minWidth: 0, bgcolor: 'background.canvas' }} data-testid="data-graph">
      <ReactFlowProvider>
        <Canvas specs={specs} readOnly={readOnly} {...props} />
      </ReactFlowProvider>
      {empty && (
        <Box sx={{ position: 'absolute', inset: 0, display: 'flex', alignItems: 'center', justifyContent: 'center', pointerEvents: 'none', color: 'text.secondary', fontSize: 13 }}>
          Drag a step from the palette to start (begin with a source).
        </Box>
      )}
      {categories.length > 0 && (
        <Box sx={{
          position: 'absolute', left: { xs: 'auto', lg: 54 }, right: { xs: 14, lg: 'auto' }, bottom: 12, display: 'flex', gap: '12px', fontSize: 12, lineHeight: 'normal', zIndex: 5,
          bgcolor: (t) => alpha(t.palette.background.paper, 0.9), p: '5px 10px', borderRadius: '6px', border: 1, borderColor: 'divider',
        }}
        >
          {categories.map((c) => (
            <LegendItem key={c} shape="square" dotSize={7} gap="5px" color={CATEGORY_COLOR[c] || '#8E8E93'} label={capitalise(c)} />
          ))}
        </Box>
      )}
    </Box>
  );
}
