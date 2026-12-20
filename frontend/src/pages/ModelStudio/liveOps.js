// Live co-editing operations (d21 "CoEditing", ISS-0121): the same GraphOps the server applies
// (backend core/engines/model_studio/live_ops.py). `diffOps` turns a local edit into operations; `applyOps` applies
// a batch someone else made. Pure functions: package in, new package out.

const clone = (value) => structuredClone(value);
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
// layout.$editing is which definition this person looks at: a view state, never sent or overwritten.
const EDITING = '$editing';

const mainName = (pkg) => {
  const sub = pkg?.submodels?.model || Object.values(pkg?.submodels || {})[0];
  return sub?.definition;
};
const keyOf = (node) => node.uid || node.id;
const findNode = (def, key) => def.nodes?.find((n) => n.uid === key) || def.nodes?.find((n) => n.id === key);
const edgeKey = (e) => `${e.src}->${e.dst}`;

function applyOne(pkg, op) {
  if (op.op === 'replace_package') {
    const next = clone(op.value);
    const editing = pkg.layout?.[EDITING];
    if (editing && next.definitions?.[editing]) next.layout = { ...(next.layout || {}), [EDITING]: editing };
    return next;
  }
  const name = op.definition || mainName(pkg);
  const def = pkg.definitions?.[name];
  if (!def) return pkg;
  if (op.op === 'set_param') {
    const node = findNode(def, op.node);
    if (!node || !op.param) return pkg; // removed meanwhile: skipped in every room
    node.params = node.params || {};
    if (op.value === null || op.value === undefined) delete node.params[op.param];
    else node.params[op.param] = op.value;
  } else if (op.op === 'set_node') {
    def.nodes = def.nodes || [];
    const i = def.nodes.findIndex((n) => n.id === op.value?.id);
    if (i < 0) def.nodes.push(clone(op.value));
    else def.nodes[i] = clone(op.value);
  } else if (op.op === 'remove_node') {
    const node = findNode(def, op.node);
    if (node) {
      const id = node.id;
      def.nodes = def.nodes.filter((n) => n !== node);
      def.edges = (def.edges || []).filter((e) => e.src.split(':')[0] !== id && e.dst.split(':')[0] !== id);
      if (pkg.layout?.[name]) delete pkg.layout[name][id];
    }
  } else if (op.op === 'add_edge' || op.op === 'remove_edge') {
    def.edges = def.edges || [];
    const at = def.edges.findIndex((e) => e.src === op.src && e.dst === op.dst);
    if (op.op === 'add_edge' && at < 0) def.edges.push({ src: op.src, dst: op.dst });
    if (op.op === 'remove_edge' && at >= 0) def.edges.splice(at, 1);
  } else if (op.op === 'set_layout') {
    pkg.layout = pkg.layout || {};
    pkg.layout[name] = pkg.layout[name] || {};
    if (op.value === null || op.value === undefined) delete pkg.layout[name][op.node];
    else pkg.layout[name][op.node] = op.value;
  }
  return pkg;
}

/** The package after a batch of operations (one that no longer applies is skipped, as on the server). */
export function applyOps(pkg, ops) {
  return (ops || []).reduce(applyOne, clone(pkg));
}

const withoutView = (layout) => {
  const { [EDITING]: _view, ...rest } = layout || {};
  return rest;
};

/** The operations that turn `prev` into `next`; a change outside nodes, edges and layout sends the whole package. */
export function diffOps(prev, next) {
  if (!prev || !next || prev === next) return [];
  const { definitions: pd, layout: pl, ...prevRest } = prev;
  const { definitions: nd, layout: nl, ...nextRest } = next;
  const names = Object.keys(nd || {});
  const shell = (def) => {
    const { nodes: _n, edges: _e, ...rest } = def || {};
    return rest;
  };
  if (!same(prevRest, nextRest) || !same(Object.keys(pd || {}).sort(), [...names].sort())
    || names.some((n) => !same(shell(pd[n]), shell(nd[n])))) {
    const value = clone(next);
    value.layout = withoutView(value.layout);
    return [{ op: 'replace_package', value }];
  }
  const removes = [];
  const sets = [];
  const edgeOps = [];
  const layoutOps = [];
  names.forEach((definition) => {
    const before = pd[definition];
    const after = nd[definition];
    const old = new Map((before.nodes || []).map((n) => [n.id, n]));
    const now = new Map((after.nodes || []).map((n) => [n.id, n]));
    old.forEach((node, id) => {
      if (!now.has(id)) removes.push({ op: 'remove_node', definition, node: keyOf(node) });
    });
    now.forEach((node, id) => {
      const was = old.get(id);
      if (!was) {
        sets.push({ op: 'set_node', definition, node: keyOf(node), value: clone(node) });
        return;
      }
      if (same(was, node)) return;
      const { params: wp, ...wasRest } = was;
      const { params: np, ...nodeRest } = node;
      if (!same(wasRest, nodeRest)) {
        sets.push({ op: 'set_node', definition, node: keyOf(node), value: clone(node) });
        return;
      }
      new Set([...Object.keys(wp || {}), ...Object.keys(np || {})]).forEach((param) => {
        const a = wp?.[param];
        const b = np?.[param];
        if (!same(a, b)) sets.push({ op: 'set_param', definition, node: keyOf(node), param, value: b === undefined ? null : clone(b) });
      });
    });
    const oldEdges = new Map((before.edges || []).map((e) => [edgeKey(e), e]));
    const newEdges = new Map((after.edges || []).map((e) => [edgeKey(e), e]));
    oldEdges.forEach((e, k) => !newEdges.has(k) && edgeOps.unshift({ op: 'remove_edge', definition, src: e.src, dst: e.dst }));
    newEdges.forEach((e, k) => !oldEdges.has(k) && edgeOps.push({ op: 'add_edge', definition, src: e.src, dst: e.dst }));
    const la = pl?.[definition] || {};
    const lb = nl?.[definition] || {};
    new Set([...Object.keys(la), ...Object.keys(lb)]).forEach((key) => {
      if (!same(la[key], lb[key]) && (lb[key] !== undefined || now.has(key) || !old.has(key))) {
        layoutOps.push({ op: 'set_layout', definition, node: key, value: lb[key] === undefined ? null : clone(lb[key]) });
      }
    });
  });
  return [...removes, ...sets, ...edgeOps, ...layoutOps];
}

/** The comment list after a comment frame (idempotent: the author's own write arrives twice). */
export function mergeComment(list, event, comment) {
  if (!list || !comment) return list;
  const threads = list.threads || [];
  const before = threads.find((t) => t.id === comment.id);
  const next = before ? threads.map((t) => (t.id === comment.id ? comment : t)) : [comment, ...threads];
  let open = list.open_count ?? 0;
  let resolved = list.resolved_count ?? 0;
  if (!before && !comment.resolved) open += 1;
  if (before && before.resolved !== comment.resolved) {
    open += comment.resolved ? -1 : 1;
    resolved += comment.resolved ? 1 : -1;
  }
  return { ...list, threads: next, open_count: Math.max(0, open), resolved_count: Math.max(0, resolved) };
}
