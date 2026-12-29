// Automatic layout with ELK's layered algorithm, run in a Web Worker so large graphs do not block the UI (d10 §2.3).
import ELK from 'elkjs/lib/elk-api.js';
import elkWorkerUrl from 'elkjs/lib/elk-worker.min.js?url';
import { GRAPH_IN, GRAPH_OUT, parseEndpoint } from './mgirOps.js';

const DEFAULT_SIZE = { width: 200, height: 72 };
const OPTIONS = {
  'elk.algorithm': 'layered',
  'elk.direction': 'DOWN',
  'elk.layered.spacing.nodeNodeBetweenLayers': '30',
  'elk.spacing.nodeNode': '32',
  'elk.layered.nodePlacement.strategy': 'BRANDES_KOEPF',
  'elk.layered.crossingMinimization.strategy': 'LAYER_SWEEP',
};

let elk = null;
const engine = () => {
  if (!elk) elk = new ELK({ workerFactory: () => new Worker(elkWorkerUrl) });
  return elk;
};

const keyOf = (ep) => {
  const e = parseEndpoint(ep);
  if (!e) return null;
  return e.node === GRAPH_IN || e.node === GRAPH_OUT ? `${e.node}:${e.port}` : e.node;
};

/**
 * Layered positions for a definition: `{key: {x, y}}`, keys as in the layout section.
 * `sizes` holds measured node sizes from the canvas (`{key: {width, height}}`).
 */
export async function elkLayout(definition, sizes = {}) {
  const keys = [
    ...definition.inputs.map((p) => `${GRAPH_IN}:${p.name}`),
    ...definition.nodes.map((n) => n.id),
    ...definition.outputs.map((p) => `${GRAPH_OUT}:${p.name}`),
  ];
  const known = new Set(keys);
  const graph = {
    id: 'root',
    layoutOptions: OPTIONS,
    children: keys.map((id) => ({ id, ...DEFAULT_SIZE, ...(sizes[id] || {}) })),
    edges: definition.edges
      .map((e, i) => ({ id: `e${i}`, sources: [keyOf(e.src)], targets: [keyOf(e.dst)] }))
      .filter((e) => known.has(e.sources[0]) && known.has(e.targets[0])),
  };
  const result = await engine().layout(graph);
  return Object.fromEntries(result.children.map((c) => [c.id, { x: c.x, y: c.y }]));
}
