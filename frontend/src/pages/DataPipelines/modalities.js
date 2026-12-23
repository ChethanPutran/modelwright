// The kinds of rows (modalities) along a data pipeline's edges, from the step catalog's `modalities` tags, so the
// editor can say at once why a connection does not fit and which palette steps fit the selected step. The same rule
// as the backend's `graph.stream_modalities` and `check_document`, which decide on save and run.

const NONE = [];

// node id -> the kinds of rows it gives ([] = not known): a source gives its tags; another step its inputs' kinds,
// narrowed to its own tags when it has some.
export function streamKinds(document, specs) {
  const tags = new Map(specs.map((s) => [s.id, s.modalities || NONE]));
  const category = new Map(specs.map((s) => [s.id, s.category]));
  const nodes = new Map((document?.nodes || []).map((n) => [n.id, n]));
  const edges = document?.edges || [];
  const out = new Map();
  const visiting = new Set();
  const kindsOf = (id) => {
    if (out.has(id)) return out.get(id);
    const node = nodes.get(id);
    if (!node || visiting.has(id)) return NONE; // a cycle is refused elsewhere
    visiting.add(id);
    const own = tags.get(node.step) || NONE;
    let kinds = NONE;
    if (category.get(node.step) === 'source') {
      kinds = own;
    } else {
      const inputs = edges.filter((e) => e.target === id).map((e) => kindsOf(e.source));
      const given = inputs.length && inputs.every((k) => k.length) ? [...new Set(inputs.flat())].sort() : NONE;
      const narrowed = given.filter((k) => own.includes(k));
      kinds = own.length && given.length ? (narrowed.length ? narrowed : own) : given;
    }
    visiting.delete(id);
    out.set(id, kinds);
    return kinds;
  };
  nodes.forEach((_, id) => kindsOf(id));
  return out;
}

const kindsText = (kinds) => [...kinds].sort().join(' or ');

// Whether a step of catalog entry `spec` can take rows of `given` kinds: yes when either is not known.
export const fits = (spec, given) => {
  const wanted = spec?.modalities || NONE;
  return !wanted.length || !given?.length || wanted.some((k) => given.includes(k));
};

// Why connecting `source` to `target` does not fit, or null.
export function connectionProblem(document, specs, source, target) {
  const nodes = new Map((document?.nodes || []).map((n) => [n.id, n]));
  const targetNode = nodes.get(target);
  const spec = specs.find((s) => s.id === targetNode?.step);
  const given = streamKinds(document, specs).get(source) || NONE;
  if (fits(spec, given)) return null;
  const title = (id) => nodes.get(id)?.title || id;
  return `${title(target)} works on ${kindsText(spec.modalities)} rows, but ${title(source)} gives ${kindsText(given)} rows`;
}
