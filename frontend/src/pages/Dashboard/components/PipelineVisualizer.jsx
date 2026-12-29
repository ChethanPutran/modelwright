// The pipeline canvas (React Flow) as the Workspace design draws it: 140 x 64 step cards on a dotted canvas, joined by
// straight and elbow lines, the running step ringed in blue with its progress. Draft steps from the assistant
// (`node.kind === 'draft'`) are the Assistant design's dashed cards with a "Draft" tag, joined by dashed lines.
// Positions come from the caller (canvasModel.placeNodes or the assistant's layout). The view starts at 100% and
// zooms only with the buttons in its corner (scrolling the page must not zoom it).
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { EdgeChangeset, Handle, NodeChangeset, Position, ReactFlow, useEdgesState, useNodesState, useViewport } from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { Box } from '@mui/material';
import { alpha, useTheme } from '@mui/material/styles';
import { categoryColor } from '../../DataPipelines/categories';
import DesignIcon from '../../../components/ui/DesignIcon';
import { getStageDefinition } from '../../../constants/pipelineStages';
import AlignGuideLines from '../../../components/ui/AlignGuideLines';
import CanvasZoomControls, { ZOOM_DURATION_MS } from '../../../components/ui/CanvasZoomControls';
import { droppedPosition, snapChanges } from '../../../utils/alignGuides';
import { NODE_H, NODE_W, edgeActive, edgePath, edgeSides, impliedPath, runningDetail, statusLine } from './builder/canvasModel';

export const DRAFT_W = 160;

const SIDES = ['left', 'right', 'top', 'bottom'];
const POSITION = { left: Position.Left, right: Position.Right, top: Position.Top, bottom: Position.Bottom };
// Where the lines meet a card: mid-height on the sides (one px below centre, as the design's lines sit), centre of
// the top and bottom edges.
const handleSx = (side, h) => ({
  width: 0, height: 0, minWidth: 0, minHeight: 0, border: 0, background: 'transparent', transform: 'none', pointerEvents: 'none',
  ...(side === 'left' && { left: 0, top: h, right: 'auto' }),
  ...(side === 'right' && { left: '100%', top: h, right: 'auto' }),
  ...(side === 'top' && { top: 0, left: '50%', bottom: 'auto' }),
  ...(side === 'bottom' && { top: '100%', left: '50%', bottom: 'auto' }),
});

function Handles({ h }) {
  return SIDES.flatMap((side) => [
    <Handle key={`s-${side}`} id={`s-${side}`} type="source" position={POSITION[side]} style={handleSx(side, h)} isConnectable={false} />,
    <Handle key={`t-${side}`} id={`t-${side}`} type="target" position={POSITION[side]} style={handleSx(side, h)} isConnectable={false} />,
  ]);
}

// Drag from the dot on a card's right edge to the dot on another card's left edge to draw an arrow; shown only when the
// canvas accepts arrows (`onConnect`).
const dotSx = (side) => ({
  width: 12, height: 12, minWidth: 12, minHeight: 12, borderRadius: '50%', border: '2px solid', borderColor: 'var(--mui-palette-primary-main, #1976d2)',
  background: 'var(--mui-palette-background-paper, #fff)', top: 33, transform: 'translateY(-50%)', cursor: 'crosshair',
  ...(side === 'right' ? { right: -7, left: 'auto' } : { left: -7, right: 'auto' }),
});

// A step with nothing to take in (`hasInput` false) or nothing to hand on (`hasOutput` false) gets no dot on that side.
function ConnectDots({ hasInput, hasOutput }) {
  return [
    hasInput && <Handle key="c-in" id="c-in" type="target" position={Position.Left} style={dotSx('left')} isConnectableStart={false} />,
    hasOutput && <Handle key="c-out" id="c-out" type="source" position={Position.Right} style={dotSx('right')} isConnectableEnd={false} />,
  ];
}

const TONE = { success: 'success.main', info: 'info.main', warning: 'warning.main', error: 'error.main', secondary: 'text.secondary' };

function StageNode({ data }) {
  const { node, selected, connectable } = data;
  const running = node.run?.status === 'running';
  const line = statusLine(node.run);
  const problem = node.problem; // 'cycle' | 'invalid' (the server refused its settings) | 'broken' | null
  const strong = running || selected;
  return (
    <Box
      sx={{
        position: 'relative', width: NODE_W, height: NODE_H, boxSizing: 'border-box', bgcolor: 'background.paper',
        border: strong ? '2px solid' : '1px solid', borderStyle: node.draft ? 'dashed' : 'solid', borderRadius: '10px',
        borderColor: problem === 'cycle' || problem === 'invalid' ? 'error.main' : problem === 'broken' ? 'warning.main' : strong ? 'primary.main' : 'control',
        p: '9px 11px', display: 'flex', flexDirection: 'column', gap: '3px', lineHeight: 'normal', cursor: 'pointer',
        boxShadow: running ? (t) => `0 0 0 4px ${alpha(t.palette.primary.main, 0.18)}` : '0 1px 3px rgba(0,0,0,0.08)',
      }}
    >
      <Box component="span" sx={{ display: 'flex', alignItems: 'center', gap: '5px', fontSize: 12, fontWeight: 600, whiteSpace: 'nowrap', flexShrink: 0 }}>
        <DesignIcon name={getStageDefinition(node.type)?.icon} size={13} color="primary.main" />
        <Box component="span" title={node.name} sx={{ minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis' }}>{node.name}</Box>
      </Box>
      {running ? (
        <>
          <Box component="span" sx={{ fontSize: 12, color: 'info.main', flexShrink: 0 }}>{runningDetail(node.run)}</Box>
          <Box component="span" sx={{ height: 4, flexShrink: 0, bgcolor: 'divider', borderRadius: '2px', overflow: 'hidden' }}>
            <Box component="span" sx={{ display: 'block', width: `${Math.round((node.run.progress || 0) * 100)}%`, height: 4, bgcolor: 'primary.main' }} />
          </Box>
        </>
      ) : (
        <>
          <Box component="span" sx={{ fontSize: 12, color: 'text.secondary', whiteSpace: 'nowrap', flexShrink: 0 }}>{node.summary || node.typeName || node.type}</Box>
          <Box component="span" sx={{ fontSize: 12, color: TONE[line.tone], flexShrink: 0 }}>{`${line.mark} ${line.text}`}</Box>
        </>
      )}
      <Handles h={33} />
      {connectable && <ConnectDots hasInput={node.hasInput !== false} hasOutput={node.hasOutput !== false} />}
    </Box>
  );
}

function DraftNode({ data }) {
  const { node } = data;
  return (
    <Box sx={{
      position: 'relative', width: DRAFT_W, border: '1.5px dashed', borderColor: node.problem ? 'error.main' : 'assistant.line',
      borderRadius: '10px', bgcolor: (t) => alpha(t.palette.background.paper, 0.85), fontSize: 12, lineHeight: 'normal', cursor: 'pointer',
    }}
    >
      <Box sx={{ display: 'flex', alignItems: 'center', gap: '6px', p: '7px 10px', borderBottom: '1px dashed', borderColor: 'divider' }}>
        <Box sx={{ width: 8, height: 8, borderRadius: '2px', bgcolor: categoryColor(node.role), flexShrink: 0 }} />
        <Box component="span" sx={{ fontWeight: 600, flexGrow: 1 }}>{node.name}</Box>
      </Box>
      <Box sx={{ p: '6px 10px 8px', color: 'text.secondary', lineHeight: 1.4 }}>{node.summary}</Box>
      <Box component="span" sx={{
        position: 'absolute', top: -9, left: 8, fontSize: 12, fontWeight: 600, color: 'assistant.text', bgcolor: 'assistant.tint',
        border: 1, borderColor: 'assistant.border', px: '6px', borderRadius: '4px',
      }}
      >
        {node.tag}
      </Box>
      <Handles h={32} />
    </Box>
  );
}

const NODE_TYPES = { stage: StageNode, draft: DraftNode };

// The line between two cards, drawn from their positions (canvasModel.edgePath) rather than React Flow's handles.
function ElbowEdge({ id, data, style }) {
  return <path id={id} d={data.d} fill="none" style={style} className="react-flow__edge-path" />;
}

const EDGE_TYPES = { elbow: ElbowEdge };

// The alignment lines of a drag, over the canvas (a child of ReactFlow, so it can read the viewport).
function GuidesLayer({ guides }) {
  return <AlignGuideLines guides={guides} viewport={useViewport()} />;
}

// `dots` is the theme colour of the canvas's dots (the Workspace's, or the lighter ones of the Assistant design).
export default function PipelineVisualizer({ nodes, edges, selectedId, onNodeClick, onPaneClick, onConnect, onDisconnect, onNodeMove, centerRef, origin = { x: 10, y: 10 }, dots = 'graph.dot', sx }) {
  const theme = useTheme();
  const [rfNodes, setNodes, onNodesChange] = useNodesState([]);
  const [rfEdges, setEdges, onEdgesStateChange] = useEdgesState([]);
  // Only selection is applied here; a removal comes back through the owner (onDisconnect) as new props, never by itself.
  const handleEdgesChange = useCallback((changes) => onEdgesStateChange(new EdgeChangeset(changes.toArray().filter((c) => c.type !== 'remove'))), [onEdgesStateChange]);
  const byId = useMemo(() => Object.fromEntries(nodes.map((n) => [n.id, n])), [nodes]);
  const [guides, setGuides] = useState([]);
  const heldRef = useRef(null); // where the guides hold the dragged card
  const flowRef = useRef(null);
  const boxRef = useRef(null);
  // The owner asks where the middle of the visible canvas is (in flow coordinates) to put a new card there.
  useEffect(() => {
    if (!centerRef) return undefined;
    const ref = centerRef;
    ref.current = () => {
      const rect = boxRef.current?.getBoundingClientRect();
      return rect && flowRef.current ? flowRef.current.screenToFlowPosition({ x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 }) : null;
    };
    return () => { ref.current = null; };
  }, [centerRef]);

  useEffect(() => {
    // Keep the sizes React Flow measured: a node without one is hidden until it is measured again.
    setNodes((current) => nodes.map((n) => ({
      id: n.id,
      measured: current.find((c) => c.id === n.id)?.measured,
      type: n.kind === 'draft' ? 'draft' : 'stage',
      position: n.position,
      data: { node: n, selected: n.id === selectedId, connectable: Boolean(onConnect) && n.kind !== 'draft' },
      draggable: n.kind !== 'draft',
    })));
  }, [nodes, selectedId, onConnect, setNodes]);

  // Lines follow the cards as they are dragged: positions come from React Flow's node state.
  const placed = useMemo(() => Object.fromEntries(rfNodes.map((n) => [n.id, n.position])), [rfNodes]);
  useEffect(() => {
    setEdges((current) => edges.filter((e) => byId[e.source] && byId[e.target] && placed[e.source] && placed[e.target]).map((e) => {
      const a = byId[e.source];
      const b = byId[e.target];
      const { from, to } = edgeSides(placed[e.source], placed[e.target]);
      const draft = a.kind === 'draft' || b.kind === 'draft';
      return {
        id: `${e.source}->${e.target}`,
        source: e.source,
        target: e.target,
        sourceHandle: `s-${from}`,
        targetHandle: `t-${to}`,
        type: 'elbow',
        // An implied arrow (a step reads from a step no arrow joins to it) is shown, never selected or deleted.
        selected: Boolean(current.find((c) => c.id === `${e.source}->${e.target}`)?.selected),
        selectable: !e.implied,
        deletable: !e.implied,
        data: { active: edgeActive(a.run, b.run), draft, implied: Boolean(e.implied), d: (e.implied ? impliedPath : edgePath)(placed[e.source], placed[e.target], draft ? 'draft' : 'stage') },
      };
    }));
  }, [edges, byId, placed, setEdges]);

  const handleConnect = useCallback((c) => onConnect?.(c.source, c.target), [onConnect]);
  // Select an arrow and press Delete: the owner decides (the canvas never drops it by itself), so a refused removal leaves it.
  const handleEdgesDelete = useCallback((gone) => {
    gone.forEach((e) => onDisconnect?.(e.source, e.target));
  }, [onDisconnect]);
  // A dragged card keeps its place: the owner stores the position (with the places of the cards laid out automatically,
  // so they do not move when the layout is recomputed), and the layout below takes it from there.
  const handleNodeDragStop = useCallback((_e, node) => {
    onNodeMove?.(node.id, droppedPosition(node, heldRef), Object.fromEntries(rfNodes.map((n) => [n.id, n.position])));
  }, [onNodeMove, rfNodes]);
  const handleNodesChange = useCallback(
    (changes) => onNodesChange(new NodeChangeset(snapChanges(changes.toArray(), rfNodes, flowRef.current?.getZoom?.() ?? 1, setGuides, heldRef))),
    [onNodesChange, rfNodes],
  );
  const handleNodeClick = useCallback((_e, node) => onNodeClick?.(node.id), [onNodeClick]);

  return (
    <Box
      ref={boxRef}
      sx={{
        flexGrow: 1, minHeight: 0, position: 'relative', bgcolor: 'background.canvas',
        backgroundImage: (t) => `radial-gradient(${dots.split('.').reduce((o, k) => o?.[k], t.palette)} 1px, transparent 1px)`, backgroundSize: '18px 18px',
        '& .react-flow__node': { cursor: 'pointer' },
        ...sx,
      }}
    >
      <ReactFlow
        nodes={rfNodes}
        edges={rfEdges.map((e) => ({
          ...e,
          style: e.data.draft
            ? { stroke: theme.palette.assistant.line, strokeWidth: 1.6, strokeDasharray: '5 4' }
            : e.data.implied
              ? { stroke: theme.palette.graph.edge, strokeWidth: 1.6, strokeDasharray: '2 4', opacity: 0.85 }
            : { stroke: e.data.active ? theme.palette.primary.main : theme.palette.graph.edge, strokeWidth: 2 },
        }))}
        nodeTypes={NODE_TYPES}
        edgeTypes={EDGE_TYPES}
        onInit={(instance) => { flowRef.current = instance; }}
        onNodesChange={handleNodesChange}
        onEdgesChange={handleEdgesChange}
        onNodeClick={handleNodeClick}
        onNodeDragStop={handleNodeDragStop}
        onPaneClick={onPaneClick}
        defaultViewport={{ x: origin.x, y: origin.y, zoom: 1 }}
        minZoom={0.3}
        maxZoom={2}
        zoomOnScroll={false}
        nodesConnectable={Boolean(onConnect)}
        onConnect={handleConnect}
        onEdgesDelete={onDisconnect ? handleEdgesDelete : undefined}
        deleteKeyCode={onDisconnect ? ['Backspace', 'Delete'] : null}
        forceColorMode="light" // the cards and the canvas take their colours from the app theme; "dark" would paint over them
        proOptions={{ hideAttribution: true }}
      >
        <GuidesLayer guides={guides} />
        <CanvasZoomControls
          onZoomIn={() => flowRef.current?.zoomIn({ duration: ZOOM_DURATION_MS })}
          onZoomOut={() => flowRef.current?.zoomOut({ duration: ZOOM_DURATION_MS })}
          onFit={() => flowRef.current?.fitView({ padding: '8%', maxZoom: 1, duration: ZOOM_DURATION_MS })}
        />
      </ReactFlow>
    </Box>
  );
}
