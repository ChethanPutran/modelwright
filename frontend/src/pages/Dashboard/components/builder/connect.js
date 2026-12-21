// Drawing an arrow between two steps on the pipeline canvas: whether it is allowed, and what it does.
// A step's inputs are the artifact fields of its catalog entry (`accept` lists kinds); a step's outputs are its
// `produces`. An arrow is refused, with a sentence saying why, when it joins a step to itself, repeats an arrow,
// closes a loop, or joins an output to a step that has no input of that kind.

// Kinds that are interchangeable as inputs: a trainer reads the data a featurizer or a collector wrote.
const FAMILY = {
  raw_data: 'data', clean_data: 'data', data: 'data',
  finetuned_model: 'model', optimized_model: 'model', model: 'model',
};
const family = (kind) => FAMILY[kind] || kind;
const nice = (kinds) => [...new Set(kinds.map(family))].map((k) => k.replace(/_/g, ' ')).join(' or ');

const artifactFields = (def) => [...(def?.fields || []), ...(def?.advancedFields || [])].filter((f) => f.type === 'artifact');

const reaches = (from, to, edges) => {
  const seen = new Set();
  const stack = [from];
  while (stack.length) {
    const id = stack.pop();
    if (id === to) return true;
    if (seen.has(id)) continue;
    seen.add(id);
    edges.forEach((e) => { if (e.source === id) stack.push(e.target); });
  }
  return false;
};

/**
 * @param {{source: string, target: string, stages: Array, edges: Array, defs: Array}} args
 *   stages: [{ id, type, name, config }], edges: [{ source, target }], defs: the stage catalog.
 * @returns {{ok: false, message: string} | {ok: true, field: object|null, value: string|null, orderOnly?: boolean}}
 *   `field` and `value` name the target's input a local (unsaved) pipeline must set to `@stage:<id>:<output>`.
 */
export function planConnection({ source, target, stages, edges, defs }) {
  const from = stages.find((s) => s.id === source);
  const to = stages.find((s) => s.id === target);
  if (!from || !to) return { ok: false, message: 'Both ends of an arrow must be steps on the canvas.' };
  if (source === target) return { ok: false, message: `${from.name} cannot feed itself.` };
  if (edges.some((e) => e.source === source && e.target === target)) {
    return { ok: false, message: `${from.name} already feeds ${to.name}.` };
  }
  if (reaches(target, source, edges)) {
    return { ok: false, message: `That would make a loop: ${to.name} already comes before ${from.name}.` };
  }
  const fromDef = defs.find((d) => d.id === from.type);
  const toDef = defs.find((d) => d.id === to.type);
  if (!fromDef || !toDef) return { ok: false, message: 'This step type is not in the stage catalog, so it cannot be connected.' };
  const produced = (fromDef.produces || []).map((p) => p.kind);
  if (!produced.length) return { ok: false, message: `${from.name} produces nothing a later step can use.` };
  const inputs = artifactFields(toDef);
  const fits = inputs
    .map((f) => ({ field: f, kind: produced.find((k) => (f.accept || []).some((a) => family(a) === family(k))) }))
    .filter((c) => c.kind);
  // A step later steps can be gated on (an evaluation: its run_if reads the pass criteria) may precede any step: the
  // arrow then carries no data and only orders the two.
  if (!fits.length && fromDef.gatesLaterSteps) return { ok: true, field: null, value: null, orderOnly: true };
  if (!inputs.length) return { ok: false, message: `${to.name} takes no input from other steps.` };
  if (!fits.length) {
    return {
      ok: false,
      message: `${from.name} produces ${nice(produced)}, but ${to.name} needs ${nice(inputs.flatMap((f) => f.accept || []))}.`,
    };
  }
  // Prefer an input nothing feeds yet.
  const free = fits.find((c) => !String(to.config?.[c.field.key] || '').startsWith('@stage:')) || fits[0];
  const outputName = from.config?.__output_names?.[free.kind] || free.kind;
  return { ok: true, field: free.field, value: `@stage:${from.id}:${outputName}` };
}

/**
 * A saved pipeline's steps as the local builder keeps them: there an arrow is the input of the step it points to (an
 * `@stage:` reference in one of its artifact fields), so each saved edge becomes that reference, chosen as drawing the
 * arrow by hand would (`planConnection`). An input that already holds a value is never overwritten; an edge that
 * cannot be expressed so is left out of the result and listed in `skipped`.
 */
export function wireSavedEdges(stages, savedEdges, defs) {
  let out = stages.map((s) => ({ ...s, config: { ...(s.config || {}) } }));
  const drawn = [];
  const skipped = [];
  for (const edge of savedEdges || []) {
    const to = out.find((s) => s.id === edge.target);
    const already = to && Object.values(to.config).some((v) => typeof v === 'string' && v.startsWith(`@stage:${edge.source}:`));
    if (already) {
      drawn.push({ source: edge.source, target: edge.target });
      continue;
    }
    const plan = planConnection({ source: edge.source, target: edge.target, stages: out, edges: drawn, defs });
    // An order-only arrow (from an evaluation, §4.7 of D22) feeds no input, so a local pipeline cannot keep it.
    const current = plan.ok && !plan.orderOnly ? to.config[plan.field.key] : undefined;
    if (!plan.ok || plan.orderOnly || (current !== undefined && current !== null && current !== '')) {
      skipped.push(edge);
      continue;
    }
    out = out.map((s) => (s.id === edge.target ? { ...s, config: { ...s.config, [plan.field.key]: plan.value } } : s));
    drawn.push({ source: edge.source, target: edge.target });
  }
  return { stages: out, skipped };
}
