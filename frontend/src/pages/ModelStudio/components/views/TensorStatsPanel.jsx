// The side panel of the tensor inspector: one node's output or parameter statistics, the activation histogram and,
// for attention nodes, the attention map of one head for one sample (GET .../inspections/{id}/attention).
import { useState } from 'react';
import { Alert, Box } from '@mui/material';
import { useTheme } from '@mui/material/styles';
import SelectBox from '../../../../components/ui/SelectBox';
import SegmentedControl from '../../../../components/ui/SegmentedControl';
import Histogram from '../../../../components/ui/Histogram';
import Heatmap from '../../../../components/ui/Heatmap';
import { MONO_STACK } from '../../../../components/Theme';
import { KIND_COLOUR } from './graphView.js';
import { shapeText, useLoad } from './viewUtils.js';
import { getAttention } from '../../api.js';

const LAB = { fontSize: 11, color: 'text.secondary', lineHeight: 'normal' };
const SEC = { fontSize: 11, fontWeight: 600, color: 'text.secondary', lineHeight: 'normal' };

// "−6.41": three significant digits with a typographic minus, as the design prints numbers.
const num = (v) => (typeof v === 'number' ? Number(v.toPrecision(3)).toString().replace('-', '−') : '—');

/** An invisible native select over one half of a label, so the label reads as text and still picks a value. */
const Picker = ({ side, value, onChange, count, text, ariaLabel }) => (
  <Box
    component="select"
    aria-label={ariaLabel}
    value={value}
    onChange={(e) => onChange(Number(e.target.value))}
    sx={{ position: 'absolute', top: 0, bottom: 0, [side]: 0, width: '50%', opacity: 0, cursor: 'pointer' }}
  >
    {Array.from({ length: count }, (_, i) => <option key={i} value={i}>{text(i)}</option>)}
  </Box>
);

function Stats({ s }) {
  const bad = (s.nan_count || 0) + (s.inf_count || 0);
  const rows = [
    ['Shape', <Box key="v" component="span" sx={{ fontFamily: MONO_STACK, fontSize: 12, lineHeight: 1.55 }}>{shapeText(s.shape)}</Box>],
    ['dtype · device', `${s.dtype} · ${s.device}`],
    ['min / max', `${num(s.min)} / ${num(s.max)}`],
    ['mean / std', `${num(s.mean)} / ${num(s.std)}`],
    ['NaN / Inf', <Box key="v" component="span" sx={{ color: bad ? 'error.main' : 'success.main' }}>{`● ${bad ? `${s.nan_count} / ${s.inf_count}` : 'None'}`}</Box>],
  ];
  return (
    <>
      <Box sx={{ display: 'grid', gridTemplateColumns: 'auto 1fr', gap: '4px 12px', fontSize: 12 }}>
        {rows.map(([k, v]) => (
          <Box key={k} sx={{ display: 'contents' }}>
            <Box component="span" sx={LAB}>{k}</Box>
            <Box component="span" sx={{ fontVariantNumeric: 'tabular-nums', lineHeight: 'normal' }}>{v}</Box>
          </Box>
        ))}
      </Box>
      {s.histogram?.counts?.length > 0 && (
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
          <Box component="span" sx={SEC}>Activation histogram</Box>
          <Histogram
            width={278}
            axisRoom={20}
            typographicMinus
            binEdges={s.histogram.bin_edges}
            counts={s.histogram.counts}
            label={`Value distribution from ${num(s.min)} to ${num(s.max)}`}
          />
        </Box>
      )}
    </>
  );
}

function Attention({ graphId, inspection, nodeId, heads }) {
  const theme = useTheme();
  const [pick, setPick] = useState({ head: null, sample: null });
  const map = useLoad(
    () => getAttention(graphId, inspection.id, { node: nodeId, head: pick.head ?? 0, sample: pick.sample ?? 0, query: 'cls' }),
    `${inspection.id}|${nodeId}|${pick.head}|${pick.sample}`,
  );
  const a = map.data;
  // The map answers with the head and sample it shows (the latest inspection's default view on first load).
  const head = a?.head ?? pick.head ?? 0;
  const sample = a?.sample ?? pick.sample ?? 0;
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
      <Box sx={{ display: 'flex', alignItems: 'center' }}>
        <Box component="span" sx={SEC}>{`Attention map · ${a?.query === 'mean' ? 'mean' : 'CLS'} → patches`}</Box>
        <Box sx={{ flexGrow: 1 }} />
        <Box component="span" sx={{ ...LAB, position: 'relative' }}>
          {`head ${head} · image ${sample}`}
          <Picker ariaLabel="Head" side="left" value={head} count={heads || 1} text={(i) => `head ${i}`} onChange={(v) => setPick({ head: v, sample })} />
          <Picker ariaLabel="Image" side="right" value={sample} count={inspection.batch_size || 1} text={(i) => `image ${i}`} onChange={(v) => setPick({ head, sample: v })} />
        </Box>
      </Box>
      {map.error && <Alert severity="error">{map.error}</Alert>}
      {a?.values && <Heatmap values={a.values} ramp={theme.palette.graph.heatRamp} cellTitle={(r, c, v) => `patch (${r}, ${c}): ${v.toFixed(2)}`} />}
      {a?.source_grid && a?.grid && (
        <Box component="span" sx={LAB}>
          {`Pooled from ${a.source_grid.join(' × ')} patches to ${a.grid.join(' × ')}.${a.note ? ` ${a.note}` : ''}`}
        </Box>
      )}
    </Box>
  );
}

/** The contents of the panel's 52 px header (InspectorPane draws the bar): the node, and Params | Output. */
export function TensorStatsHeader({ node, nodeId, tab, onTab }) {
  return (
    <>
      <Box sx={{ width: 8, height: 8, borderRadius: '2px', bgcolor: KIND_COLOUR[node?.category] || 'primary.main' }} />
      <Box component="span" sx={{ fontSize: 13, fontWeight: 600, lineHeight: 'normal' }}>{node?.label || nodeId || 'Tensor inspector'}</Box>
      <Box sx={{ flexGrow: 1 }} />
      <SegmentedControl variant="track" ariaLabel="Statistics of" value={tab} onChange={onTab} options={[{ id: 'params', label: 'Params' }, { id: 'output', label: 'Output' }]} />
    </>
  );
}

export default function TensorStatsPanel({ graphId, inspection, nodeId, tab }) {
  const [param, setParam] = useState('');
  const nodes = inspection?.nodes || {};
  const node = nodes[nodeId];
  const params = Object.keys(node?.params || {});
  const shownParam = params.includes(param) ? param : params[0];
  return (
    <Box sx={{ p: '12px 16px', display: 'flex', flexDirection: 'column', gap: '12px' }}>
      {!node && <Box component="span" sx={LAB}>{Object.keys(nodes).length ? 'Pick a node on the graph.' : 'Run one batch to see each node\'s tensors.'}</Box>}
      {node && tab === 'output' && <Stats s={node.output} />}
      {node && tab === 'params' && (
        params.length ? (
          <>
            <SelectBox
              aria-label="Parameter"
              value={shownParam}
              onChange={(e) => setParam(e.target.value)}
            >
              {params.map((p) => <option key={p} value={p}>{p}</option>)}
            </SelectBox>
            <Stats s={node.params[shownParam]} />
          </>
        ) : <Box component="span" sx={LAB}>This node has no parameters.</Box>
      )}
      {node?.has_attention && <Attention key={nodeId} graphId={graphId} inspection={inspection} nodeId={nodeId} heads={node.heads} />}
    </Box>
  );
}
