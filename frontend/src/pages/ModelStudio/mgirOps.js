// Pure edit operations on an MGIR package (docs/design/d09-graph-ir.md, d10 §2.2).
// The MGIR document is the source of truth; the canvas is derived from it. Every function returns a new package.

export const GRAPH_IN = '$in';
export const GRAPH_OUT = '$out';

const clone = (value) => structuredClone(value);

export const mainDefinitionName = (pkg) => {
  const sub = pkg?.submodels?.model || Object.values(pkg?.submodels || {})[0];
  return sub?.definition || Object.keys(pkg?.definitions || {})[0];
};

export const mainDefinition = (pkg) => pkg?.definitions?.[mainDefinitionName(pkg)];

// The definition shown on the canvas is kept in `layout.$editing` (layout is outside the content hash).
const EDITING = '$editing';

export const editingName = (pkg) => {
  const name = pkg?.layout?.[EDITING];
  return name && pkg.definitions?.[name] ? name : mainDefinitionName(pkg);
};

export const editingDefinition = (pkg) => pkg?.definitions?.[editingName(pkg)];

export const setEditing = (pkg, name) => {
  const next = clone(pkg);
  next.layout = next.layout || {};
  if (!name || name === mainDefinitionName(next)) delete next.layout[EDITING];
  else next.layout[EDITING] = name;
  return next;
};

/** The submodel role of a definition: "model", "objective" or null for a reusable subgraph. */
export const definitionRole = (pkg, name) =>
  Object.entries(pkg?.submodels || {}).find(([, sub]) => sub.definition === name)?.[0] || null;

const withDef = (pkg, edit) => {
  const next = clone(pkg);
  const name = editingName(next);
  next.layout = next.layout || {};
  next.layout[name] = next.layout[name] || {};
  edit(next.definitions[name], next.layout[name], next);
  return next;
};

export const parseEndpoint = (text) => {
  const at = String(text).indexOf(':');
  return at < 0 ? null : { node: text.slice(0, at), port: text.slice(at + 1) };
};

const snake = (label) =>
  String(label)
    .replace(/([a-z0-9])([A-Z])/g, '$1_$2')
    .replace(/[^A-Za-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .toLowerCase() || 'node';

export const IDENTIFIER = /^[a-z_][a-z0-9_]{0,63}$/;

export const uniqueId = (definition, base) => {
  const taken = new Set([
    ...definition.nodes.map((n) => n.id),
    ...definition.inputs.map((p) => p.name),
    ...definition.outputs.map((p) => p.name),
  ]);
  let stem = snake(base);
  if (!/^[a-z_]/.test(stem)) stem = `n_${stem}`;
  if (!taken.has(stem)) return stem;
  for (let i = 1; ; i += 1) {
    if (!taken.has(`${stem}${i}`)) return `${stem}${i}`;
  }
};

/** Params a new node starts with: required fields get the backend's suggested value. */
export const initialParams = (manifest) => {
  const schema = manifest.params_schema || {};
  const params = {};
  (schema.required || []).forEach((name) => {
    const prop = schema.properties?.[name] || {};
    if (prop['x-suggested'] !== undefined) params[name] = prop['x-suggested'];
  });
  return params;
};

export const addNode = (pkg, manifest, position) => {
  let createdId = null;
  const next = withDef(pkg, (def, layout) => {
    createdId = uniqueId(def, manifest.label);
    def.nodes.push({ id: createdId, uid: createdId, op: manifest.id, params: initialParams(manifest) });
    layout[createdId] = [Math.round(position.x), Math.round(position.y)];
  });
  return { pkg: next, id: createdId };
};

export const removeElements = (pkg, nodeIds = [], edgeIds = []) =>
  withDef(pkg, (def, layout) => {
    const drop = new Set(nodeIds);
    const dropEdges = new Set(edgeIds);
    const inputs = new Set(def.inputs.map((p) => `${GRAPH_IN}:${p.name}`).filter((k) => drop.has(k)));
    const outputs = new Set(def.outputs.map((p) => `${GRAPH_OUT}:${p.name}`).filter((k) => drop.has(k)));
    def.nodes = def.nodes.filter((n) => !drop.has(n.id));
    def.inputs = def.inputs.filter((p) => !inputs.has(`${GRAPH_IN}:${p.name}`));
    def.outputs = def.outputs.filter((p) => !outputs.has(`${GRAPH_OUT}:${p.name}`));
    const gone = (ep) => {
      const e = parseEndpoint(ep);
      if (!e) return true;
      if (e.node === GRAPH_IN || e.node === GRAPH_OUT) return drop.has(`${e.node}:${e.port}`);
      return drop.has(e.node);
    };
    def.edges = def.edges.filter((e) => !dropEdges.has(edgeId(e)) && !gone(e.src) && !gone(e.dst));
    drop.forEach((id) => delete layout[id]);
  });

export const edgeId = (edge) => `${edge.src}->${edge.dst}`;

/** Connect src → dst; an input port takes one edge, so an existing edge into dst is replaced. */
export const connect = (pkg, src, dst) =>
  withDef(pkg, (def) => {
    def.edges = def.edges.filter((e) => e.dst !== dst);
    def.edges.push({ src, dst });
  });

export const setParam = (pkg, nodeId, name, value) =>
  withDef(pkg, (def) => {
    const node = def.nodes.find((n) => n.id === nodeId);
    if (!node) return;
    node.params = { ...(node.params || {}) };
    if (value === undefined) delete node.params[name];
    else node.params[name] = value;
  });

const renameEndpoint = (text, oldNode, newNode) => {
  const e = parseEndpoint(text);
  return e && e.node === oldNode ? `${newNode}:${e.port}` : text;
};

export const renameNode = (pkg, oldId, newId) =>
  withDef(pkg, (def, layout) => {
    const node = def.nodes.find((n) => n.id === oldId);
    if (!node) return;
    node.id = newId;
    def.edges = def.edges.map((e) => ({
      src: renameEndpoint(e.src, oldId, newId),
      dst: renameEndpoint(e.dst, oldId, newId),
    }));
    if (layout[oldId]) {
      layout[newId] = layout[oldId];
      delete layout[oldId];
    }
  });

export const renamePort = (pkg, kind, oldName, newName) =>
  withDef(pkg, (def, layout) => {
    const list = kind === GRAPH_IN ? def.inputs : def.outputs;
    const port = list.find((p) => p.name === oldName);
    if (!port) return;
    port.name = newName;
    const from = `${kind}:${oldName}`;
    const to = `${kind}:${newName}`;
    def.edges = def.edges.map((e) => ({
      src: e.src === from ? to : e.src,
      dst: e.dst === from ? to : e.dst,
    }));
    if (layout[from]) {
      layout[to] = layout[from];
      delete layout[from];
    }
  });

export const moveNode = (pkg, key, position) =>
  withDef(pkg, (_def, layout) => {
    layout[key] = [Math.round(position.x), Math.round(position.y)];
  });

export const setInputType = (pkg, name, type) =>
  withDef(pkg, (def) => {
    const port = def.inputs.find((p) => p.name === name);
    if (port) port.type = { ...(port.type || {}), ...type };
  });

export const addGraphPort = (pkg, kind, position) => {
  let created = null;
  const next = withDef(pkg, (def, layout) => {
    created = uniqueId(def, kind === GRAPH_IN ? 'x' : 'y');
    if (kind === GRAPH_IN) {
      def.inputs.push({ name: created, type: { dtype: 'float32', shape: ['B', 16] } });
    } else {
      def.outputs.push({ name: created });
    }
    layout[`${kind}:${created}`] = [Math.round(position.x), Math.round(position.y)];
  });
  return { pkg: next, id: `${kind}:${created}` };
};

export const setSymbolExample = (pkg, name, example) => {
  const next = clone(pkg);
  next.symbols = { ...(next.symbols || {}) };
  next.symbols[name] = { ...(next.symbols[name] || { kind: 'dim', min: 1 }), example };
  return next;
};

/** Apply a validator fix (`fixes[].op`, d09 §11.3). Returns the package unchanged for unknown ops. */
export const applyFix = (pkg, op, catalog) => {
  if (op.type === 'set_param') return setParam(pkg, op.node, op.param, op.value);
  if (op.type === 'connect') return connect(pkg, op.src, op.dst);
  if (op.type === 'set_input_dtype') {
    const def = editingDefinition(pkg);
    const source = def.edges.find((e) => e.dst === `${op.node}:x`);
    const from = source && parseEndpoint(source.src);
    if (from?.node === GRAPH_IN) return setInputType(pkg, from.port, { dtype: op.value });
    return pkg;
  }
  if (op.type === 'insert_before') {
    const manifest = catalog?.byId?.[op.op];
    if (!manifest) return pkg;
    const def = editingDefinition(pkg);
    const dst = `${op.node}:${op.port}`;
    const incoming = def.edges.find((e) => e.dst === dst);
    const layout = pkg.layout?.[editingName(pkg)]?.[op.node] || [0, 0];
    const { pkg: withNode, id } = addNode(pkg, manifest, { x: layout[0] + 220, y: layout[1] - 60 });
    let next = withNode;
    Object.entries(op.params || {}).forEach(([k, v]) => {
      next = setParam(next, id, k, v);
    });
    const inPort = manifest.inputs[0]?.name || 'x';
    const outPort = manifest.outputs[0]?.name || 'out';
    if (incoming) next = connect(next, incoming.src, `${id}:${inPort}`);
    return connect(next, `${id}:${outPort}`, dst);
  }
  return pkg;
};

/** Positions from an automatic layout ({key: {x, y}}) applied to the edited definition. */
export const applyPositions = (pkg, positions) =>
  withDef(pkg, (_def, layout) => {
    Object.entries(positions).forEach(([k, p]) => {
      layout[k] = [Math.round(p.x), Math.round(p.y)];
    });
  });

/** Fallback layered layout (longest path from a graph input) when ELK is unavailable. */
export const tidyLayout = (pkg) =>
  withDef(pkg, (def, layout) => {
    const keys = [
      ...def.inputs.map((p) => `${GRAPH_IN}:${p.name}`),
      ...def.nodes.map((n) => n.id),
      ...def.outputs.map((p) => `${GRAPH_OUT}:${p.name}`),
    ];
    const keyOf = (ep) => {
      const e = parseEndpoint(ep);
      if (!e) return null;
      return e.node === GRAPH_IN || e.node === GRAPH_OUT ? `${e.node}:${e.port}` : e.node;
    };
    const parents = new Map(keys.map((k) => [k, []]));
    def.edges.forEach((e) => {
      const s = keyOf(e.src);
      const d = keyOf(e.dst);
      if (parents.has(d) && parents.has(s)) parents.get(d).push(s);
    });
    const depth = new Map();
    const visiting = new Set();
    const depthOf = (k) => {
      if (depth.has(k)) return depth.get(k);
      if (visiting.has(k)) return 0;
      visiting.add(k);
      const ps = parents.get(k) || [];
      const d = ps.length ? Math.max(...ps.map(depthOf)) + 1 : 0;
      visiting.delete(k);
      depth.set(k, d);
      return d;
    };
    keys.forEach(depthOf);
    const rows = new Map();
    keys.forEach((k) => {
      const d = depth.get(k);
      rows.set(d, [...(rows.get(d) || []), k]);
    });
    rows.forEach((row, d) => {
      row.forEach((k, i) => {
        layout[k] = [Math.round((i - (row.length - 1) / 2) * 260), d * 120];
      });
    });
  });

export const sanitizeName = (name) => snake(name).slice(0, 64);

// ---- subgraphs (d09 §4, d10 §7) ---------------------------------------------------------------------------------------

const SUBGRAPH_COLOR = '#0f766e';
const PARAM_TYPES = { int: 'integer', float: 'number', bool: 'boolean' };

/** A palette/inspector manifest for a definition used as a node (`op` = the definition name). */
export const definitionManifest = (pkg, name) => {
  const def = pkg.definitions[name];
  const params = (def.params || []).filter((p) => typeof p?.name === 'string');
  return {
    id: name,
    category: 'subgraph',
    label: name,
    summary: def.doc || `Subgraph with ${def.nodes.length} node(s)`,
    inputs: def.inputs.map((p) => ({ name: p.name, dtype: 'any', shape: '' })),
    outputs: def.outputs.map((p) => ({ name: p.name })),
    params_schema: {
      type: 'object',
      required: params.filter((p) => p.default === undefined).map((p) => p.name),
      properties: Object.fromEntries(
        params.map((p) => [
          p.name,
          {
            type: PARAM_TYPES[p.type] || 'integer',
            'x-kind': p.type || 'int',
            description: p.doc || '',
            ...(p.default !== undefined ? { default: p.default } : { 'x-suggested': 1 }),
          },
        ]),
      ),
      'x-order': params.map((p) => p.name),
    },
    ui: { color: SUBGRAPH_COLOR, icon: 'bundles', inline_params: params.map((p) => p.name) },
    subgraph: true,
  };
};

/** The component catalog plus the package's reusable definitions (not the model or the objective itself). */
export const withDefinitions = (catalog, pkg) => {
  if (!catalog || !pkg) return catalog;
  const editing = editingName(pkg);
  const manifests = Object.keys(pkg.definitions)
    .filter((name) => !definitionRole(pkg, name) && name !== editing)
    .map((name) => definitionManifest(pkg, name));
  // Every definition stays resolvable by id, so instances of it render even while it is being edited.
  const all = Object.keys(pkg.definitions).map((name) => definitionManifest(pkg, name));
  return {
    ...catalog,
    categories: [...catalog.categories, { id: 'subgraph', label: 'Subgraphs (this package)' }],
    components: [...catalog.components, ...manifests],
    byId: { ...catalog.byId, ...Object.fromEntries(all.map((m) => [m.id, m])) },
  };
};

const uniqueDefinitionName = (pkg, base) => {
  if (!pkg.definitions[base]) return base;
  for (let i = 2; ; i += 1) if (!pkg.definitions[`${base}${i}`]) return `${base}${i}`;
};

const keyOfEndpoint = (ep) => {
  const e = parseEndpoint(ep);
  if (!e) return null;
  return e.node === GRAPH_IN || e.node === GRAPH_OUT ? `${e.node}:${e.port}` : e.node;
};

const centroid = (points) => {
  if (!points.length) return [0, 0];
  const sum = points.reduce((acc, p) => [acc[0] + p[0], acc[1] + p[1]], [0, 0]);
  return [Math.round(sum[0] / points.length), Math.round(sum[1] / points.length)];
};

const typeSpec = (described) =>
  described ? { dtype: described.dtype, shape: described.shape.map((d) => (/^\d+$/.test(d) ? Number(d) : d)) } : undefined;

/**
 * Move the selected nodes of the edited definition into a new definition and put one instance in their place.
 * Each distinct outside source feeding the selection becomes an input (typed from `edgeTypes`, the validator's
 * edge types keyed by edge id), and each inside output used outside becomes an output.
 */
export const groupIntoSubgraph = (pkg, nodeIds, edgeTypes = {}, baseName = 'Block') => {
  const inside = new Set(nodeIds);
  const outer = editingDefinition(pkg);
  if (!outer || !outer.nodes.some((n) => inside.has(n.id))) return { pkg, name: null };
  const next = clone(pkg);
  const outerName = editingName(next);
  const def = next.definitions[outerName];
  next.layout = next.layout || {};
  const outerLayout = (next.layout[outerName] = next.layout[outerName] || {});
  const name = uniqueDefinitionName(next, baseName);
  const sub = { doc: '', params: [], inputs: [], outputs: [], nodes: [], edges: [] };
  const subLayout = {};
  const isInside = (ep) => inside.has(keyOfEndpoint(ep));

  sub.nodes = def.nodes.filter((n) => inside.has(n.id));
  const used = new Set(sub.nodes.map((n) => n.id));
  const portName = (base) => {
    let stem = snake(base);
    if (!/^[a-z_]/.test(stem)) stem = `p_${stem}`;
    let candidate = stem;
    for (let i = 1; used.has(candidate); i += 1) candidate = `${stem}${i}`;
    used.add(candidate);
    return candidate;
  };

  const inputFor = new Map(); // outside source -> input name
  const outputFor = new Map(); // inside source -> output name
  const outerEdges = [];
  def.edges.forEach((e) => {
    const srcIn = isInside(e.src);
    const dstIn = isInside(e.dst);
    if (srcIn && dstIn) sub.edges.push(e);
    else if (!srcIn && dstIn) {
      if (!inputFor.has(e.src)) {
        const port = portName(parseEndpoint(e.dst)?.port || 'x');
        inputFor.set(e.src, port);
        const type = typeSpec(edgeTypes[edgeId(e)]);
        sub.inputs.push(type ? { name: port, type } : { name: port });
      }
      sub.edges.push({ src: `${GRAPH_IN}:${inputFor.get(e.src)}`, dst: e.dst });
    } else if (srcIn && !dstIn) {
      if (!outputFor.has(e.src)) {
        const port = portName(outputFor.size ? `y${outputFor.size}` : 'y');
        outputFor.set(e.src, port);
        sub.outputs.push({ name: port });
        sub.edges.push({ src: e.src, dst: `${GRAPH_OUT}:${port}` });
      }
      outerEdges.push({ src: `@:${outputFor.get(e.src)}`, dst: e.dst });
    } else outerEdges.push(e);
  });

  const points = sub.nodes.map((n) => outerLayout[n.id]).filter(Boolean);
  const [cx, cy] = centroid(points);
  const ys = points.map((p) => p[1]);
  sub.nodes.forEach((n) => {
    if (outerLayout[n.id]) subLayout[n.id] = outerLayout[n.id];
    delete outerLayout[n.id];
  });
  sub.inputs.forEach((p, i) => {
    subLayout[`${GRAPH_IN}:${p.name}`] = [cx + (i - (sub.inputs.length - 1) / 2) * 220, Math.min(cy, ...ys) - 120];
  });
  sub.outputs.forEach((p, i) => {
    subLayout[`${GRAPH_OUT}:${p.name}`] = [cx + (i - (sub.outputs.length - 1) / 2) * 220, Math.max(cy, ...ys) + 120];
  });

  def.nodes = def.nodes.filter((n) => !inside.has(n.id));
  const instance = uniqueId(def, snake(name));
  def.nodes.push({ id: instance, uid: instance, op: name, params: {} });
  def.edges = [
    ...outerEdges.map((e) => (e.src.startsWith('@:') ? { src: `${instance}:${e.src.slice(2)}`, dst: e.dst } : e)),
    ...[...inputFor].map(([src, port]) => ({ src, dst: `${instance}:${port}` })),
  ];
  outerLayout[instance] = [cx, cy];
  next.definitions[name] = sub;
  next.layout[name] = subLayout;
  return { pkg: next, name, instance };
};

const substituteParams = (value, bindings) => {
  if (typeof value !== 'string' || !value.startsWith('=') || !Object.keys(bindings).length) return value;
  return value.replace(/[A-Za-z_][A-Za-z0-9_]*/g, (word) =>
    Object.prototype.hasOwnProperty.call(bindings, word) ? `(${JSON.stringify(bindings[word])})` : word,
  );
};

/** Replace an instance with a copy of its definition's nodes (ids prefixed with the instance id). */
export const expandInstance = (pkg, instanceId) => {
  const outer = editingDefinition(pkg);
  const inst = outer?.nodes.find((n) => n.id === instanceId);
  const sub = inst && pkg.definitions[inst.op];
  if (!sub) return pkg;
  const bindings = {};
  (sub.params || []).forEach((p) => {
    if (inst.params?.[p.name] !== undefined) bindings[p.name] = inst.params[p.name];
    else if (p.default !== undefined) bindings[p.name] = p.default;
  });
  return withDef(pkg, (def, layout, next) => {
    const taken = new Set(def.nodes.map((n) => n.id));
    const rename = new Map();
    sub.nodes.forEach((n) => {
      let id = `${inst.id}_${n.id}`.slice(0, 64);
      for (let i = 2; taken.has(id); i += 1) id = `${inst.id}_${n.id}${i}`.slice(0, 64);
      taken.add(id);
      rename.set(n.id, id);
    });
    const inner = (ep) => {
      const e = parseEndpoint(ep);
      return e && rename.has(e.node) ? `${rename.get(e.node)}:${e.port}` : ep;
    };
    const feeding = Object.fromEntries(
      def.edges.filter((e) => parseEndpoint(e.dst)?.node === inst.id).map((e) => [parseEndpoint(e.dst).port, e.src]),
    );
    const consumers = def.edges.filter((e) => parseEndpoint(e.src)?.node === inst.id);
    const resolveSrc = (ep) => {
      const e = parseEndpoint(ep);
      return e?.node === GRAPH_IN ? feeding[e.port] : inner(ep);
    };
    const edges = def.edges.filter((e) => parseEndpoint(e.src)?.node !== inst.id && parseEndpoint(e.dst)?.node !== inst.id);
    sub.edges.forEach((e) => {
      const dst = parseEndpoint(e.dst);
      if (dst?.node === GRAPH_OUT) {
        const src = resolveSrc(e.src);
        consumers
          .filter((c) => parseEndpoint(c.src).port === dst.port)
          .forEach((c) => src && edges.push({ src, dst: c.dst }));
      } else {
        const src = resolveSrc(e.src);
        if (src) edges.push({ src, dst: inner(e.dst) });
      }
    });
    def.edges = edges;
    def.nodes = def.nodes.filter((n) => n.id !== inst.id);
    sub.nodes.forEach((n) => {
      const params = Object.fromEntries(Object.entries(n.params || {}).map(([k, v]) => [k, substituteParams(v, bindings)]));
      def.nodes.push({ ...clone(n), id: rename.get(n.id), uid: rename.get(n.id), params });
    });
    const subLayout = next.layout?.[inst.op] || {};
    const [cx, cy] = centroid(sub.nodes.map((n) => subLayout[n.id]).filter(Boolean));
    const [ix, iy] = layout[inst.id] || [0, 0];
    sub.nodes.forEach((n, i) => {
      const p = subLayout[n.id] || [0, i * 110];
      layout[rename.get(n.id)] = [p[0] - cx + ix, p[1] - cy + iy];
    });
    delete layout[inst.id];
  });
};

/**
 * Add an objective (loss) graph for the model: `pred` typed like the model's first output and a `target` matching
 * the usual task (class indices for [B, C] logits, otherwise the same shape), connected through a default loss.
 */
export const addObjective = (pkg, outputType) => {
  if (pkg.submodels?.objective) return setEditing(pkg, pkg.submodels.objective.definition);
  const next = clone(pkg);
  const name = uniqueDefinitionName(next, 'Objective');
  const pred = typeSpec(outputType) || { dtype: 'float32', shape: ['B', 1] };
  const classes = pred.shape.length === 2 && typeof pred.shape[1] === 'number' && pred.shape[1] > 1;
  const target = classes ? { dtype: 'int64', shape: [pred.shape[0]] } : { ...pred, dtype: 'float32' };
  const loss = classes ? 'core.loss.CrossEntropy@1' : 'core.loss.MSE@1';
  next.definitions[name] = {
    doc: 'Training loss: compares the model prediction with the target.',
    params: [],
    inputs: [{ name: 'pred', type: { ...pred, dtype: 'float32' } }, { name: 'target', type: target }],
    outputs: [{ name: 'loss' }],
    nodes: [{ id: 'loss_fn', uid: 'loss_fn', op: loss, params: {} }],
    edges: [
      { src: `${GRAPH_IN}:pred`, dst: 'loss_fn:pred' },
      { src: `${GRAPH_IN}:target`, dst: 'loss_fn:target' },
      { src: 'loss_fn:out', dst: `${GRAPH_OUT}:loss` },
    ],
  };
  next.submodels = { ...next.submodels, objective: { definition: name } };
  next.layout = { ...(next.layout || {}), [name]: { [`${GRAPH_IN}:pred`]: [-130, 0], [`${GRAPH_IN}:target`]: [130, 0], loss_fn: [0, 130], [`${GRAPH_OUT}:loss`]: [0, 260] } };
  return setEditing(next, name);
};

// ---- definition parameters (d09 §4.2, d10 §7) --------------------------------------------------------------------------

export const DEFINITION_PARAM_TYPES = ['int', 'float', 'bool'];

const renameWord = (text, from, to) =>
  text.replace(/[A-Za-z_][A-Za-z0-9_]*/g, (word) => (word === from ? to : word));

/**
 * Replace the parameters of definition `name`. With `rename` ({ from, to }), expressions (`=...`) and symbolic input
 * shapes inside the definition follow the new name, and instances everywhere keep their argument under it. Arguments
 * for parameters that no longer exist are dropped from the instances.
 */
export const setDefinitionParams = (pkg, name, params, rename = null) => {
  if (!pkg?.definitions?.[name]) return pkg;
  const next = clone(pkg);
  const def = next.definitions[name];
  def.params = params.map((p) => {
    const out = { name: p.name, type: p.type || 'int' };
    if (p.default !== undefined && p.default !== null && p.default !== '') out.default = p.default;
    if (p.doc) out.doc = p.doc;
    return out;
  });
  if (rename && rename.from !== rename.to) {
    def.nodes.forEach((n) => {
      Object.entries(n.params || {}).forEach(([k, v]) => {
        if (typeof v === 'string' && v.startsWith('=')) n.params[k] = renameWord(v, rename.from, rename.to);
      });
    });
    def.inputs.forEach((p) => {
      if (p.type?.shape) p.type.shape = p.type.shape.map((d) => (typeof d === 'string' ? renameWord(d, rename.from, rename.to) : d));
    });
  }
  const names = new Set(def.params.map((p) => p.name));
  Object.values(next.definitions).forEach((other) => {
    other.nodes.forEach((n) => {
      if (n.op !== name || !n.params) return;
      if (rename && Object.prototype.hasOwnProperty.call(n.params, rename.from)) {
        n.params[rename.to] = n.params[rename.from];
        delete n.params[rename.from];
      }
      Object.keys(n.params).forEach((k) => {
        if (!names.has(k)) delete n.params[k];
      });
    });
  });
  return next;
};

// ---- peek inside an instance on the parent canvas (d10 §7) --------------------------------------------------------------

export const PEEK_PAD = 24;
export const PEEK_HEADER = 44;
const PEEK_NODE = { width: 200, height: 72 };

/**
 * A read-only view of the definition behind instance `inst`, laid out inside a frame: child nodes with positions
 * relative to the frame (ids `<instance>/<inner id>`), the inner edges, and the frame size. Nothing in the package
 * changes; `sizes` are measured node sizes keyed by child id.
 */
export const instancePreview = (pkg, inst, sizes = {}) => {
  const sub = pkg?.definitions?.[inst.op];
  if (!sub) return null;
  const subLayout = pkg.layout?.[inst.op] || {};
  const prefix = `${inst.id}/`;
  const items = [
    ...sub.inputs.map((p) => ({ key: `${GRAPH_IN}:${p.name}`, kind: 'graphInput', port: p })),
    ...sub.nodes.map((n) => ({ key: n.id, kind: 'component', node: n })),
    ...sub.outputs.map((p) => ({ key: `${GRAPH_OUT}:${p.name}`, kind: 'graphOutput', port: p })),
  ];
  const at = items.map((it, i) => subLayout[it.key] || [0, i * 110]);
  const size = (it) => sizes[prefix + it.key] || PEEK_NODE;
  const minX = Math.min(...at.map((p) => p[0]));
  const minY = Math.min(...at.map((p) => p[1]));
  const maxX = Math.max(...items.map((it, i) => at[i][0] + size(it).width));
  const maxY = Math.max(...items.map((it, i) => at[i][1] + size(it).height));
  const children = items.map((it, i) => ({
    id: prefix + it.key,
    kind: it.kind,
    node: it.node,
    port: it.port,
    position: { x: at[i][0] - minX + PEEK_PAD, y: at[i][1] - minY + PEEK_HEADER },
  }));
  const local = (ep) => {
    const e = parseEndpoint(ep);
    if (!e) return null;
    const boundary = e.node === GRAPH_IN || e.node === GRAPH_OUT;
    return { node: prefix + (boundary ? `${e.node}:${e.port}` : e.node), handle: e.port };
  };
  const edges = sub.edges
    .map((e) => ({ id: prefix + edgeId(e), source: local(e.src), target: local(e.dst) }))
    .filter((e) => e.source && e.target);
  return {
    children,
    edges,
    width: Math.max(260, maxX - minX + 2 * PEEK_PAD),
    height: maxY - minY + PEEK_HEADER + PEEK_PAD,
  };
};

/**
 * Add a discriminator for GAN training (gan.py): its input is typed like the model's (generator's) first output and
 * a small MLP maps it to one logit per row. Opens it for editing.
 */
export const addDiscriminator = (pkg, sampleType) => {
  if (pkg.submodels?.discriminator) return setEditing(pkg, pkg.submodels.discriminator.definition);
  const next = clone(pkg);
  const name = uniqueDefinitionName(next, 'Discriminator');
  const sample = typeSpec(sampleType) || { dtype: 'float32', shape: ['B', 2] };
  const dims = sample.shape.slice(1);
  const features = dims.every((d) => typeof d === 'number') ? dims.reduce((a, b) => a * b, 1) : 1;
  const nodes = [];
  const edges = [];
  let prev = `${GRAPH_IN}:x`;
  if (dims.length > 1) {
    nodes.push({ id: 'flat', uid: 'flat', op: 'core.tensor.Flatten@1', params: {} });
    edges.push({ src: prev, dst: 'flat:x' });
    prev = 'flat:out';
  }
  nodes.push(
    { id: 'fc1', uid: 'fc1', op: 'core.nn.Linear@1', params: { in_features: features, out_features: 128 } },
    { id: 'act', uid: 'act', op: 'core.act.LeakyReLU@1', params: { negative_slope: 0.2 } },
    { id: 'fc2', uid: 'fc2', op: 'core.nn.Linear@1', params: { in_features: 128, out_features: 1 } },
  );
  edges.push(
    { src: prev, dst: 'fc1:x' },
    { src: 'fc1:out', dst: 'act:x' },
    { src: 'act:out', dst: 'fc2:x' },
    { src: 'fc2:out', dst: `${GRAPH_OUT}:logit` },
  );
  next.definitions[name] = {
    doc: 'GAN discriminator: one logit per row, high for real samples (training task "gan").',
    params: [],
    inputs: [{ name: 'x', type: { ...sample, dtype: 'float32' } }],
    outputs: [{ name: 'logit' }],
    nodes,
    edges,
  };
  next.submodels = { ...next.submodels, discriminator: { definition: name } };
  const layout = { [`${GRAPH_IN}:x`]: [0, 0] };
  nodes.forEach((n, i) => {
    layout[n.id] = [0, 120 * (i + 1)];
  });
  layout[`${GRAPH_OUT}:logit`] = [0, 120 * (nodes.length + 1)];
  next.layout = { ...(next.layout || {}), [name]: layout };
  return setEditing(next, name);
};

/**
 * The inspector line for a node's `x-source` annotation (the place in a paper that describes it, d09 §5.1), or null.
 * `stated: false` means the paper does not give this value: the reader or a default chose it.
 */
export const sourceText = (node) => {
  const source = node?.['x-source'];
  if (!source || typeof source !== 'object') return null;
  const page = source.page == null ? '' : `, page ${source.page}`;
  return source.stated === false ? `Not stated in the paper${page}` : `From the paper${page}`;
};
