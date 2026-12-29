// A read-only graph for the Model Studio sub-screens (code view, tensor inspector, revision diff): boxes with a
// colour bar, title and subtitle, a status border and tag, and edges with shape labels. Nodes without a position are
// laid out with ELK. It has its own React Flow store, so it can sit in a dialog above the studio canvas.
import { memo, useEffect, useMemo, useState } from 'react';
import { Background, Handle, MarkerType, Position, ReactFlow, ReactFlowProvider } from '@xyflow/react';
import { Box, Typography } from '@mui/material';
import { useTheme } from '@mui/material/styles';
import { elkLayout } from '../../layout.js';

const TONE = { error: 'error.main', warning: 'warning.main', success: 'success.main', info: 'info.main', selected: 'primary.main' };

const PreviewNode = memo(({ data }) => {
  const tone = TONE[data.tone];
  return (
    <Box
      title={data.tip || undefined}
      sx={{
        width: 190, bgcolor: 'background.paper', borderRadius: '10px', position: 'relative', opacity: data.faded ? 0.85 : 1,
        border: tone ? 2 : 1, borderStyle: data.dashed ? 'dashed' : 'solid', borderColor: tone || 'divider',
        boxShadow: data.tone === 'selected' ? 3 : 1, px: 1.25, py: 0.75, cursor: data.clickable ? 'pointer' : 'default',
      }}
    >
      <Handle type="target" position={Position.Top} isConnectable={false} style={{ opacity: 0 }} />
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.75 }}>
        <Box sx={{ width: 8, height: 8, borderRadius: '2px', bgcolor: data.color || 'text.disabled', flexShrink: 0 }} />
        <Typography noWrap sx={{ fontSize: 12, fontWeight: 600, textDecoration: data.strike ? 'line-through' : 'none' }}>
          {data.title}
        </Typography>
      </Box>
      {data.sub && (
        <Typography noWrap sx={{ display: 'block', fontSize: 11, color: 'text.secondary', fontFamily: data.mono ? 'monospace' : undefined }}>
          {data.sub}
        </Typography>
      )}
      {data.tag && (
        <Box
          component="span"
          sx={{
            position: 'absolute', top: -9, right: 8, px: 0.75, borderRadius: '4px', fontSize: 11, fontWeight: 600,
            bgcolor: tone || 'text.secondary', color: 'background.paper',
          }}
        >
          {data.tag}
        </Box>
      )}
      <Handle type="source" position={Position.Bottom} isConnectable={false} style={{ opacity: 0 }} />
    </Box>
  );
});
PreviewNode.displayName = 'PreviewNode';

const nodeTypes = { preview: PreviewNode };

/** Positions for the nodes that have none (ELK on aliased ids, since node keys may contain ':'). */
const usePositions = (nodes, edges) => {
  const missing = nodes.some((n) => !n.position);
  const layoutKey = missing ? JSON.stringify([nodes.map((n) => n.id), edges.map((e) => [e.source, e.target])]) : null;
  const [laid, setLaid] = useState({ key: null, positions: {} });
  useEffect(() => {
    if (!layoutKey) return undefined;
    let alive = true;
    const alias = Object.fromEntries(nodes.map((n, i) => [n.id, `n${i}`]));
    const back = Object.fromEntries(Object.entries(alias).map(([k, v]) => [v, k]));
    const definition = {
      inputs: [],
      outputs: [],
      nodes: nodes.map((n) => ({ id: alias[n.id] })),
      edges: edges.filter((e) => alias[e.source] && alias[e.target]).map((e) => ({ src: `${alias[e.source]}:o`, dst: `${alias[e.target]}:i` })),
    };
    const sizes = Object.fromEntries(Object.values(alias).map((a) => [a, { width: 190, height: 56 }]));
    elkLayout(definition, sizes)
      .then((p) => alive && setLaid({ key: layoutKey, positions: Object.fromEntries(Object.entries(p).map(([a, xy]) => [back[a], xy])) }))
      .catch(() => alive && setLaid({ key: layoutKey, positions: Object.fromEntries(nodes.map((n, i) => [n.id, { x: 0, y: i * 90 }])) }));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [layoutKey]);
  return laid.key === layoutKey ? laid.positions : null;
};

function Graph({ nodes, edges, onNodeClick }) {
  const theme = useTheme();
  const positions = usePositions(nodes, edges);
  const flowNodes = useMemo(
    () =>
      nodes.map((n, i) => ({
        id: n.id,
        type: 'preview',
        position: n.position || positions?.[n.id] || { x: 0, y: i * 90 },
        data: { ...n, clickable: Boolean(onNodeClick) },
        draggable: false,
        connectable: false,
      })),
    [nodes, positions, onNodeClick],
  );
  const flowEdges = useMemo(() => {
    const colour = (tone) => (tone ? theme.palette[tone]?.main : theme.palette.text.disabled);
    return edges.map((e) => ({
      id: e.id || `${e.source}->${e.target}`,
      source: e.source,
      target: e.target,
      label: e.label,
      labelStyle: { fontFamily: 'monospace', fontSize: 11, fill: e.tone ? colour(e.tone) : theme.palette.text.secondary },
      labelBgStyle: { fill: theme.palette.background.paper },
      labelBgPadding: [4, 2],
      labelBgBorderRadius: 4,
      markerEnd: { type: MarkerType.ArrowClosed, width: 14, height: 14, color: colour(e.tone) },
      style: { stroke: colour(e.tone), strokeWidth: e.tone ? 2 : 1.5, strokeDasharray: e.dashed ? '5 4' : undefined },
    }));
  }, [edges, theme]);
  if (nodes.some((n) => !n.position) && !positions) return null;
  return (
    <ReactFlow
      key={positions ? 'laid' : 'given'}
      nodes={flowNodes}
      edges={flowEdges}
      nodeTypes={nodeTypes}
      onNodeClick={onNodeClick ? (_, n) => onNodeClick(n.id) : undefined}
      nodesDraggable={false}
      nodesConnectable={false}
      edgesFocusable={false}
      fitView
      fitViewOptions={{ padding: '7%', minZoom: 0.6, maxZoom: 1 }}
      minZoom={0.2}
      proOptions={{ hideAttribution: true }}
      forceColorMode={theme.palette.mode}
    >
      <Background gap={18} />
    </ReactFlow>
  );
}

/** `nodes`: [{id, title, sub, color, tone, tag, tip, dashed, strike, faded, mono, position?}]; `edges`: [{source, target, label, tone, dashed}]. */
export default function GraphPreview({ nodes, edges, onNodeClick, sx }) {
  return (
    <Box sx={{ position: 'relative', minHeight: 0, height: '100%', bgcolor: 'action.hover', ...sx }}>
      <ReactFlowProvider>
        <Graph nodes={nodes} edges={edges} onNodeClick={onNodeClick} />
      </ReactFlowProvider>
    </Box>
  );
}
