// The lineage graph (GET /pipelines/lineage) as one chain, newest on the left: what was made from the artifact, the
// artifact, then the runs and inputs it was made from. Runs become their own links between an artifact and its inputs
// (only upstream: a run that used the artifact shows as what it made). Each item has a `kind` the chain colours and
// names: deployment, model, run, pipeline (a data pipeline's run), dataset, or raw (data nothing here produced).
import { isUnnamed, shortUri } from '../../../utils/artifactName.js';
import { formatDuration } from '../../../utils/format.js';
import { secondsBetween, utcDate } from '../time.js';

const NODE_KIND = { endpoint: 'deployment', model: 'model', data: 'dataset' };
const day = (iso) => utcDate(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' });

// A folder named by an id is called after the run that made it: "Training output · run #7".
function labelOf(node, uri, edges) {
  if (!isUnnamed(uri)) return node.label || shortUri(uri);
  const made = edges.find((e) => e.dst === uri && e.run_number != null);
  return made ? `${made.step_name} output · run #${made.run_number}` : shortUri(uri);
}

export function lineageChain(graph, uri) {
  const nodes = Object.fromEntries((graph?.nodes || []).map((n) => [n.uri, n]));
  const edges = graph?.edges || [];
  const depth = { [uri]: 0 };
  const queue = [uri];
  while (queue.length) {
    const cur = queue.shift();
    edges.forEach((e) => {
      if (e.dst === cur && depth[e.src] === undefined) { depth[e.src] = depth[cur] - 2; queue.push(e.src); }
      if (e.src === cur && depth[e.dst] === undefined) { depth[e.dst] = depth[cur] + 2; queue.push(e.dst); }
    });
  }
  const produced = new Set(edges.map((e) => e.dst));
  const items = Object.entries(depth).map(([u, d]) => {
    const n = nodes[u] || { uri: u, kind: 'data' };
    const kind = n.kind === 'data' && !produced.has(u) ? 'raw' : NODE_KIND[n.kind] || n.kind;
    return { key: u, depth: d, kind, label: labelOf(n, u, edges), sub: n.detail || '', uri: u, selected: u === uri };
  });
  // The run that made each artifact up to the selected one, between the artifact and its inputs.
  const runs = {};
  edges.forEach((e) => {
    if (depth[e.dst] === undefined || depth[e.dst] > 0 || !e.execution_id || runs[e.execution_id]) return;
    const data = e.pipeline_kind === 'data';
    const time = formatDuration(secondsBetween(e.started_at, e.run_ended_at), { spaced: true });
    runs[e.execution_id] = {
      key: `run:${e.execution_id}`, depth: depth[e.dst] - 1, kind: data ? 'pipeline' : 'run', execution_id: e.execution_id,
      label: data ? e.pipeline_name : `run #${e.run_number ?? '?'}`,
      sub: data
        ? (e.run_steps ? `${e.run_steps} steps` : e.step_name)
        : [e.started_at ? day(e.started_at) : null, e.run_ended_at ? time : null].filter(Boolean).join(' · '),
    };
  });
  return [...items, ...Object.values(runs)].sort((a, b) => b.depth - a.depth);
}

/** The run that produced `uri`, from the lineage edges into it. */
export const producingRun = (graph, uri) => (graph?.edges || []).find((e) => e.dst === uri && e.execution_id)?.execution_id || null;
