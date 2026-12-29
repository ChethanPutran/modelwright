// Canvas nodes for Model Studio: a library component, a graph input and a graph output (d10 §5), and the edge that
// carries a tensor-shape label. Sizes and colours follow the Studio design (210 x 38 px nodes, 2 px grey edges).
// A definition whose layout asks for cards (d09 §5.1, layout.$view) draws 140 px cards instead, a title row and a
// caption, with edges from side to side (Validation and CoEditing designs).
import { memo } from 'react';
import { BaseEdge, EdgeLabelRenderer, Handle, Position, getSmoothStepPath, getStraightPath } from '@xyflow/react';
import { Box, Chip, Typography } from '@mui/material';
import { useTheme } from '@mui/material/styles';
import { MONO_STACK } from '../../../components/Theme';
import DesignIcon from '../../../components/ui/DesignIcon.jsx';
import { ThreadPin } from './views/CommentsPanel.jsx';
import { CARD_BOTTOM, CARD_TOP } from '../constants.js';

const SEVERITY = { error: 'error.main', warning: 'graph.customBar' };
const BADGE = { error: { bg: 'error.main', t: '!' }, warning: { bg: 'warning.main', t: '▲' } };

/** The round problem badge on a node's top-right corner (Validation design). */
const Badge = ({ severity }) =>
  BADGE[severity] ? (
    <Box
      component="span"
      sx={{
        position: 'absolute', top: -10, right: -10, minWidth: 20, height: 20, px: '5px', boxSizing: 'border-box', borderRadius: '10px',
        bgcolor: BADGE[severity].bg, color: 'common.white', fontSize: 12, fontWeight: 700, display: 'flex', alignItems: 'center',
        justifyContent: 'center', border: 2, borderColor: 'background.paper',
      }}
    >
      {BADGE[severity].t}
    </Box>
  ) : null;
export const NODE_WIDTH = 210;
export const NODE_HEIGHT = 38;
export const CARD_WIDTH = 140;
// Where a card's side edges meet it, from its top (the middle of the title row and caption).
export const CARD_PORT_Y = 30;

const KIND = { input: 'secondary.main', module: 'primary.main', loss: 'graph.customBar' };

/** "[B, 32, 112, 112]": the size a node produces (its first output, as the checker worked it out), or '' before it is checked. */
const outputSize = (info) => {
  const t = Object.values(info?.outputs || {})[0];
  return t?.shape ? `[${t.shape.join(', ')}]` : t?.label || '';
};

/** "uint8 [B, 3, 224, 224]": a declared port type as a card caption. */
const typeCaption = (type) => (type ? `${type.dtype} [${(type.shape || []).join(', ')}]` : '');

const cardHandles = (ports, type) => ports.flatMap((p, i) => {
  const side = { top: CARD_PORT_Y + i * 8, width: 8, height: 8, minWidth: 0, minHeight: 0, border: 0 };
  return type === 'target'
    ? [
      <Handle key={p.name} id={p.name} type="target" position={Position.Left} style={side} />,
      <Handle key={`${p.name}${CARD_TOP}`} id={`${p.name}${CARD_TOP}`} type="target" position={Position.Top} style={handleStyle(i, ports.length)} />,
    ]
    : [
      <Handle key={p.name} id={p.name} type="source" position={Position.Right} style={side} />,
      <Handle key={`${p.name}${CARD_BOTTOM}`} id={`${p.name}${CARD_BOTTOM}`} type="source" position={Position.Bottom} style={handleStyle(i, ports.length)} />,
    ];
});

/**
 * A node drawn as a card: its icon in the colour of its kind and the title over a caption. `presence` ({name, color}) marks the node a
 * co-editor is on (a coloured border and name tag), `pin` the open comment thread on it.
 */
function Card({ title, caption, kind, icon, selected, severity, presence, pin, inputs = [], outputs = [] }) {
  const tone = severity ? SEVERITY[severity] : presence ? presence.color : selected ? 'primary.main' : null;
  return (
    <Box
      sx={{
        width: CARD_WIDTH, boxSizing: 'content-box', position: 'relative', bgcolor: 'background.paper', fontSize: 12,
        border: tone ? 2 : 1, borderColor: tone || 'graph.control', borderRadius: '10px',
        boxShadow: tone ? '0 0 0 3px rgba(0,0,0,0.04)' : '0 1px 3px rgba(0,0,0,0.08)', lineHeight: 'normal',
        '& .react-flow__handle': { bgcolor: 'graph.edge', opacity: 0, '@media (hover: none)': { opacity: 1 } },
        '&:hover .react-flow__handle, & .react-flow__handle.connectingto, & .react-flow__handle.connectingfrom': { opacity: 1 },
      }}
    >
      {cardHandles(inputs, 'target')}
      <Box sx={{ display: 'flex', alignItems: 'center', gap: '6px', p: '7px 10px', borderBottom: 1, borderColor: 'graph.softLine' }}>
        <DesignIcon name={icon} size={13} color={KIND[kind]} />
        <Box component="span" sx={{ fontWeight: 600, flexGrow: 1, minWidth: 0 }}>{title}</Box>
      </Box>
      <Box sx={{ p: '6px 10px 8px', color: 'text.secondary', lineHeight: 1.4, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>{caption}</Box>
      {presence?.tag && (
        <Box
          component="span"
          sx={{ position: 'absolute', top: -10, left: 8, fontSize: 12, fontWeight: 600, color: 'common.white', bgcolor: presence.color, p: '1px 6px', borderRadius: '4px', whiteSpace: 'nowrap' }}
        >
          {presence.tag}
        </Box>
      )}
      <Badge severity={severity} />
      {pin && !severity && (
        <ThreadPin thread={pin} size={22} sx={{ position: 'absolute', top: -11, right: -11, border: 2, borderColor: 'background.paper', boxShadow: '0 1px 3px rgba(0,0,0,0.2)', fontSize: 12 }} />
      )}
      {cardHandles(outputs, 'source')}
    </Box>
  );
}

const formatValue = (value) => {
  if (Array.isArray(value)) return value.join('×');
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  return String(value);
};

/** "32 · 3 · stride 2": the node's headline parameters; short names (p, stride, dim) keep their name. */
const paramSummary = (names, params) =>
  names
    .filter((k) => params?.[k] !== undefined)
    .map((k) => (k.length <= 6 ? `${k} ${formatValue(params[k])}` : formatValue(params[k])))
    .join(' · ');

// The first port sits in the middle, so a chain of nodes is a straight line; further ports go to the right.
const handleStyle = (index, count) => ({
  left: index === 0 ? '50%' : `${50 + (40 * index) / Math.max(count - 1, 1)}%`,
  width: 8,
  height: 8,
  minWidth: 0,
  minHeight: 0,
  border: 0,
});

const nodeBox = (selected, severity, io) => ({
  width: NODE_WIDTH,
  height: NODE_HEIGHT,
  boxSizing: 'border-box',
  bgcolor: io ? 'graph.ioNode' : 'background.paper',
  border: selected || severity ? 2 : 1,
  borderColor: severity ? SEVERITY[severity] : selected ? 'primary.main' : 'graph.control',
  borderRadius: '8px',
  display: 'flex',
  alignItems: 'center',
  gap: 1,
  px: selected || severity ? '9px' : '10px',
  fontSize: 12,
  whiteSpace: 'nowrap',
  position: 'relative',
  boxShadow: selected ? '0 0 0 4px rgba(0,122,255,0.18)' : '0 1px 2px rgba(0,0,0,0.06)',
  '& .react-flow__handle': { bgcolor: 'graph.edge', opacity: 0, '@media (hover: none)': { opacity: 1 } },
  '&:hover .react-flow__handle, & .react-flow__handle.connectingto, & .react-flow__handle.connectingfrom': { opacity: 1 },
});

export const ComponentNode = memo(({ data, selected }) => {
  const { node, manifest, info, severity, pin, card, presence } = data;
  const inputs = manifest?.inputs || [];
  const outputs = manifest?.outputs || [];
  const inline = manifest?.subgraph ? Object.keys(node.params || {}) : manifest?.ui?.inline_params || [];
  // The node's own caption (MGIR `note`) replaces the parameter summary; its `label` replaces the component name.
  const detail = node.note || paramSummary(inline, node.params);
  // A block shows its name in bold; a node the user labelled shows the label plainly.
  const bold = Boolean(manifest?.subgraph) && !node.label;
  const size = outputSize(info);
  if (card) {
    return (
      <Card
        title={node.label || manifest?.label || node.op}
        caption={detail || node.id}
        kind={manifest?.category === 'loss' ? 'loss' : 'module'}
        icon={manifest?.ui?.icon || 'components'}
        selected={selected}
        severity={severity}
        presence={presence}
        pin={pin}
        inputs={inputs}
        outputs={outputs}
      />
    );
  }

  return (
    <Box title={node.id} sx={nodeBox(selected, severity, false)}>
      {inputs.map((p, i) => (
        <Handle key={p.name} id={p.name} type="target" position={Position.Top} style={handleStyle(i, inputs.length)} />
      ))}
      {/* The component's icon in the colour of its kind, then the name, the headline settings and the output size. */}
      <DesignIcon name={manifest?.ui?.icon || 'components'} size={14} color={KIND[manifest?.category === 'loss' ? 'loss' : 'module']} />
      <Box component={bold ? 'b' : 'span'} sx={{ flexShrink: 0, maxWidth: '45%', overflow: 'hidden', textOverflow: 'ellipsis' }}>{node.label || manifest?.label || node.op}</Box>
      {detail && <Box component="span" sx={{ color: 'text.secondary', overflow: 'hidden', textOverflow: 'ellipsis', minWidth: 0, flexGrow: 1 }}>{detail}</Box>}
      {size && <Box component="span" title={`Output ${size}`} sx={{ ml: 'auto', flexShrink: 0, fontFamily: MONO_STACK, fontSize: 12, color: 'text.secondary' }}>{size}</Box>}
      <Badge severity={severity} />
      {pin && !severity && (
        <ThreadPin thread={pin} size={22} sx={{ position: 'absolute', top: -11, right: -11, border: 2, borderColor: 'background.paper', boxShadow: '0 1px 3px rgba(0,0,0,0.2)', fontSize: 12 }} />
      )}
      {outputs.map((p, i) => (
        <Handle key={p.name} id={p.name} type="source" position={Position.Bottom} style={handleStyle(i, outputs.length)} />
      ))}
    </Box>
  );
});
ComponentNode.displayName = 'ComponentNode';

const IOBox = ({ name, icon, kind, selected, severity, children }) => (
  <Box sx={nodeBox(selected, severity, true)}>
    {children}
    <Badge severity={severity} />
    <DesignIcon name={icon} size={14} color={KIND.input} />
    <b>{name}</b>
    <Box component="span" sx={{ color: 'text.secondary', overflow: 'hidden', textOverflow: 'ellipsis' }}>{kind}</Box>
  </Box>
);

export const GraphInputNode = memo(({ data, selected }) => {
  const { port, severity, card } = data;
  if (card) {
    return <Card title={port.label || port.name} caption={port.note || typeCaption(port.type) || 'input'} kind="input" icon="sources" selected={selected} severity={severity} outputs={[port]} />;
  }
  return (
    <IOBox name={port.label || port.name} icon="sources" kind="input" selected={selected} severity={severity}>
      <Handle id={port.name} type="source" position={Position.Bottom} style={handleStyle(0, 1)} />
    </IOBox>
  );
});
GraphInputNode.displayName = 'GraphInputNode';

export const GraphOutputNode = memo(({ data, selected }) => {
  const { port, severity, role, card } = data;
  if (card) {
    return <Card title={port.label || port.name} caption={port.note || (role ? `output → ${role}` : 'output')} kind="input" icon="upload" selected={selected} severity={severity} inputs={[port]} />;
  }
  return (
    <IOBox name={port.label || port.name} icon="upload" kind={role ? `output → ${role}` : 'output'} selected={selected} severity={severity}>
      <Handle id={port.name} type="target" position={Position.Top} style={handleStyle(0, 1)} />
    </IOBox>
  );
});
GraphOutputNode.displayName = 'GraphOutputNode';

/** An edge with its tensor shape written beside the line (straight when the ends line up, else a rounded step). */
export const ShapeEdge = memo(({ id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, label, style, markerEnd, selected, data }) => {
  const theme = useTheme();
  const skip = Boolean(data?.skip);
  const error = Boolean(data?.error);
  const card = Boolean(data?.card);
  const straight = Math.abs(sourceX - targetX) < 2 || Math.abs(sourceY - targetY) < 2;
  // A skip connection between nodes in one column is drawn as a bracket along their right edges (Studio design).
  const bracket = skip && Math.abs(sourceX - targetX) < NODE_WIDTH / 2;
  let path;
  let midX;
  let midY;
  if (bracket) {
    const x = sourceX + NODE_WIDTH / 2;
    const y1 = sourceY - NODE_HEIGHT + 11;
    const y2 = targetY + 9;
    path = `M${x} ${y1} H${x + 11} V${y2} H${x}`;
    midX = x + 20;
    midY = (y1 + y2) / 2;
  } else if (card && !straight) {
    // Between rows of cards: a curve from the bottom of one to the top of the other (CoEditing design).
    const m = (sourceY + targetY) / 2;
    path = `M${sourceX} ${sourceY} C${sourceX} ${m} ${targetX} ${m} ${targetX} ${targetY}`;
    midX = (sourceX + targetX) / 2;
    midY = m;
  } else {
    [path, midX, midY] = straight
      ? getStraightPath({ sourceX, sourceY, targetX, targetY })
      : getSmoothStepPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, borderRadius: 8 });
  }
  return (
    <>
      <BaseEdge id={id} path={path} markerEnd={markerEnd} style={{
          stroke: error ? theme.palette.error.main : selected ? theme.palette.primary.main : skip ? theme.palette.graph.skip : card ? theme.palette.graph.lineNumber : theme.palette.graph.edge,
          strokeWidth: card && !error ? 1.6 : 2,
          strokeDasharray: error ? '5 4' : undefined,
          ...style,
        }} />
      {label && (
        <EdgeLabelRenderer>
          <Box
            component="span"
            className="nodrag nopan"
            sx={{
              position: 'absolute', pointerEvents: 'none', fontFamily: skip ? undefined : MONO_STACK, fontSize: 12, whiteSpace: 'nowrap',
              color: error ? 'common.white' : skip ? 'secondary.main' : 'text.secondary',
              ...(error ? { bgcolor: 'error.main', px: '4px', borderRadius: '3px', fontWeight: 600 } : {}),
              // On cards the shape sits on the canvas colour, centred over the edge.
              ...(card && !error ? { bgcolor: 'background.canvas', px: '3px' } : {}),
              // On cards the label starts just left of the gap between two cards in a row, or beside a line between rows.
              transform: card
                ? (Math.abs(sourceY - targetY) >= 2
                  ? `translate(${sourceX - 24}px, ${midY - 28}px)`
                  // A shape mismatch hangs below its edge (Validation design), a shape sits above it.
                  : error ? `translate(${sourceX - 46}px, ${sourceY + 14}px)` : `translate(${sourceX - 29}px, ${sourceY - 40}px)`)
                : bracket
                  ? `translate(${midX}px, ${midY - 8}px)`
                  : `translate(${sourceX + 9}px, ${sourceY - 2}px)`,
            }}
          >
            {label}
          </Box>
        </EdgeLabelRenderer>
      )}
    </>
  );
});
ShapeEdge.displayName = 'ShapeEdge';

/** A subgraph instance shown open on the parent canvas: its inner nodes are read-only children of this frame. */
export const SubgraphFrameNode = memo(({ data, selected, width, height }) => {
  const { node, manifest, severity, onCollapse, onOpen } = data;
  const inputs = manifest?.inputs || [];
  const outputs = manifest?.outputs || [];
  const color = manifest?.ui?.color || '#0f766e';
  const border = severity ? SEVERITY[severity] : selected ? 'primary.main' : color;
  return (
    <Box
      sx={{
        width,
        height,
        border: 2,
        borderStyle: 'dashed',
        borderColor: border,
        borderRadius: 2,
        bgcolor: 'rgba(15, 118, 110, 0.04)',
        position: 'relative',
      }}
    >
      {inputs.map((p, i) => (
        <Handle key={p.name} id={p.name} type="target" position={Position.Top} style={handleStyle(i, inputs.length)} />
      ))}
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, px: 1.25, py: 0.75 }}>
        <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
          {manifest?.label || node.op}
        </Typography>
        <Typography variant="caption" sx={{ color: 'text.secondary', fontFamily: 'monospace', flex: 1 }}>
          {node.id} · read-only view
        </Typography>
        <Chip size="small" label="Edit" onClick={onOpen} className="nodrag" sx={{ height: 20, fontSize: 12 }} />
        <Chip
          size="small"
          label="Collapse"
          color="primary"
          variant="outlined"
          onClick={onCollapse}
          className="nodrag"
          sx={{ height: 20, fontSize: 12 }}
        />
      </Box>
      {outputs.map((p, i) => (
        <Handle key={p.name} id={p.name} type="source" position={Position.Bottom} style={handleStyle(i, outputs.length)} />
      ))}
    </Box>
  );
});
SubgraphFrameNode.displayName = 'SubgraphFrameNode';
