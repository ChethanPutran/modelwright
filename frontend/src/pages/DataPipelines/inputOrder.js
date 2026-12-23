// A step that tells its inputs apart (the catalog's `ordered_inputs`: a Join) takes them in the order their edges
// were drawn, as the backend's `graph.inputs_as_connected` does. The canvas labels those edges with the input's place,
// so the first side of a Join can be seen.

const PLACES = ['first', 'second'];

// edge id (`source->target`) -> its label, for the edges into steps with ordered inputs.
export function inputLabels(document, specs) {
  const ordered = new Set(specs.filter((s) => s.ordered_inputs).map((s) => s.id));
  const stepOf = new Map((document?.nodes || []).map((n) => [n.id, n.step]));
  const sources = new Map(); // target -> its sources, in edge order
  const labels = new Map();
  for (const e of document?.edges || []) {
    if (!ordered.has(stepOf.get(e.target))) continue;
    const seen = sources.get(e.target) || [];
    if (seen.includes(e.source)) continue; // a repeated edge is the same input
    seen.push(e.source);
    sources.set(e.target, seen);
    const place = PLACES[seen.length - 1];
    labels.set(`${e.source}->${e.target}`, place ? `${place} input` : `input ${seen.length}`);
  }
  return labels;
}
