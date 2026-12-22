// Pure helpers of the generator editor (D25 §9): the modalities offered from the kinds, a verifier chain's edits and the
// dirty check. No React, so tests/dataGenerators.test.mjs can test them.

export const MODALITY_LABELS = { tabular: 'Tabular', timeseries: 'Time series', image: 'Image', text: 'Text' };

/** The modalities the kinds cover, in catalog order, each with its kinds and whether any is available. */
export function modalitiesOf(kinds) {
  const out = [];
  for (const kind of kinds || []) {
    let entry = out.find((m) => m.id === kind.modality);
    if (!entry) {
      entry = { id: kind.modality, label: MODALITY_LABELS[kind.modality] || kind.modality, kinds: [], available: false };
      out.push(entry);
    }
    entry.kinds.push(kind);
    entry.available = entry.available || Boolean(kind.available);
  }
  return out;
}

/** A field's default, for a verifier added to the chain. */
const defaults = (fields) => Object.fromEntries((fields || []).filter((f) => f.default !== undefined).map((f) => [f.key, f.default]));

/** The verifiers that may be added: those for the modality and not in the chain yet. */
export const addableVerifiers = (verifiers, modality, chain) =>
  (verifiers || []).filter((v) => v.modalities.includes(modality) && !(chain || []).some((step) => step.id === v.id));

export function addVerifier(chain, spec) {
  return [...(chain || []), { id: spec.id, settings: defaults(spec.fields) }];
}

export function moveVerifier(chain, index, delta) {
  const target = index + delta;
  if (target < 0 || target >= chain.length) return chain;
  const next = [...chain];
  [next[index], next[target]] = [next[target], next[index]];
  return next;
}

export const removeVerifier = (chain, index) => chain.filter((_, i) => i !== index);

/** Whether the edited generator differs from the saved one (name or document). */
export const isDirty = (saved, edited) =>
  Boolean(saved && edited) && (saved.name !== edited.name || JSON.stringify(saved.document) !== JSON.stringify(edited.document));

/** 'generated → kept' with the drop reasons, for the preview and the report. */
export function funnelText(funnel) {
  if (!funnel) return '';
  const dropped = Object.entries(funnel.dropped || {});
  const head = `Generated ${funnel.generated.toLocaleString()} → kept ${funnel.kept.toLocaleString()}`;
  return dropped.length ? `${head} · dropped ${dropped.map(([k, n]) => `${k} ${n.toLocaleString()}`).join(', ')}` : head;
}

const STOP_REASONS = {
  cost_cap: 'stopped at the cost cap',
  attempts: 'stopped: the model kept answering with fewer rows than asked',
};

/** '$0.0123' (four places under a dollar), or '' when there is no cost (a kind that calls no model). */
export const costText = (cost) => (typeof cost === 'number' ? `$${cost < 1 ? cost.toFixed(4) : cost.toFixed(2)}` : '');

/** What a kind that calls a model did: requests (and cached answers), tokens, cost and why it stopped early. */
export function generationText(generation) {
  if (!generation) return '';
  const requests = `${generation.requests ?? 0} request${generation.requests === 1 ? '' : 's'}`;
  const cached = generation.cached ? ` (+${generation.cached} cached)` : '';
  const tokens = `${(generation.input_tokens ?? 0).toLocaleString()} tokens in, ${(generation.output_tokens ?? 0).toLocaleString()} out`;
  const parts = [`${requests}${cached}`, tokens, costText(generation.cost ?? 0)];
  if (generation.failed_requests) parts.push(`${generation.failed_requests} failed`);
  if (generation.unparseable_answer) parts.push(`${generation.unparseable_answer} unreadable`);
  if (generation.stopped) parts.push(STOP_REASONS[generation.stopped] || `stopped: ${generation.stopped}`);
  return parts.join(' · ');
}

/** Options of a field that names a project resource (`optionsFrom`), such as the decontamination verifier's dataset. */
export function resourceOptions(field, datasets) {
  if (field?.optionsFrom !== 'datasets') return null;
  return (datasets || []).map((d) => ({ value: d.id, label: d.version ? `${d.name} ${d.version}` : d.name }));
}

/** A field error from the API ({ detail: { message, field } }) as { field, message }; field is e.g. 'settings.n_classes'. */
export function fieldError(err) {
  const detail = err?.detail;
  return detail && typeof detail === 'object' && detail.field ? { field: detail.field, message: detail.message } : null;
}
