// The data pipeline's graph, editable: step cards on a dotted canvas that you drag to move, connect by dragging from a
// step's right port to another's left port, and delete with the Delete key. Steps are dragged in from the palette.
// Each card shows the backend's one-line summary and the rows it produced in the last preview or build (node_stats).
// The document is owned by the screen: this component reports edits through the on* props.
import { useCallback, useMemo, useState } from 'react';
import { Background, BackgroundVariant, Handle, Position, ReactFlow, ReactFlowProvider, applyNodeChanges, useReactFlow } from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { Box } from '@mui/material';
import { alpha } from '@mui/material/styles';
import LegendItem from '../../components/ui/LegendItem.jsx';
import { categoryColor, CATEGORY_COLOR } from './categories';
import { STEP_DRAG_TYPE } from './StepPalette.jsx';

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
        <Box sx={{ width: 8, height: 8, borderRadius: '2px', bgcolor: categoryColor(spec?.category), flexShrink: 0 }} />
        <Box component="span" sx={{ fontWeight: 600 }}>{node.title}</Box>
      </Box>
      <Box sx={{ p: '6px 10px', color: 'text.secondary', lineHeight: 1.4, overflowWrap: 'anywhere' }}>{node.summary || spec?.name || node.step}</Box>
      <Box sx={{ display: 'flex', justifyContent: 'space-between', p: '4px 10px 7px', fontSize: 11 }}>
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

function Canvas({ document, specs, stats, selectedId, onSelect, onAddAt, onMove, onConnect, onRemove, readOnly }) {
  const flow = useReactFlow();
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
  const edges = useMemo(() => (document?.edges || []).map((e) => ({ id: `${e.source}->${e.target}`, source: e.source, target: e.target })), [document]);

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
      onNodesChange={(changes) => setNodes((cur) => applyNodeChanges(changes.filter((c) => c.type !== 'remove'), cur))}
      onNodeClick={(_, n) => onSelect(n.id)}
      onPaneClick={() => onSelect(null)}
      onNodeDragStop={(_, n) => onMove(n.id, n.position)}
      onConnect={(c) => onConnect(c.source, c.target)}
      onNodesDelete={(deleted) => onRemove(deleted.map((n) => n.id), [])}
      onEdgesDelete={(deleted) => onRemove([], deleted.map((e) => [e.source, e.target]))}
      deleteKeyCode={readOnly ? null : ['Delete', 'Backspace']}
      onDragOver={(e) => { e.preventDefault(); e.dataTransfer.dropEffect = 'move'; }}
      onDrop={onDrop}
      fitView
      fitViewOptions={{ maxZoom: 1, padding: 0.3 }}
      minZoom={0.2}
      proOptions={{ hideAttribution: true }}
    >
      <Background variant={BackgroundVariant.Dots} gap={18} size={1} />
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
          position: 'absolute', left: 14, bottom: 12, display: 'flex', gap: '12px', fontSize: 11, lineHeight: 'normal', zIndex: 5,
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
