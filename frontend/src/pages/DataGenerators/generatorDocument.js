// Pure helpers of the generator editor (D25 §9): the modalities offered from the kinds, a verifier chain's edits and the
// dirty check. No React, so tests/dataGenerators.test.mjs can test them.

export const MODALITY_LABELS = { tabular: 'Tabular', timeseries: 'Time series', image: 'Image', audio: 'Audio', text: 'Text' };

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

const METHOD_LABELS = { gaussian_copula: 'Gaussian copula', tvae: 'TVAE', ctgan: 'CTGAN' };

/** What a kind that learns from a table did: the method, the rows and columns it learned, epochs and loss, skipped columns. */
export function fittedText(fitted) {
  if (!fitted) return '';
  const method = METHOD_LABELS[fitted.method] || fitted.method;
  const parts = [`${method} fitted on ${(fitted.train_rows ?? 0).toLocaleString()} rows, ${(fitted.columns || []).length} columns`];
  if (fitted.epochs) parts.push(`${fitted.epochs} epochs, loss ${fitted.loss}${fitted.device === 'cuda' ? ' (GPU)' : ''}`);
  const skipped = Object.keys(fitted.skipped || {});
  if (skipped.length) parts.push(`skipped ${skipped.join(', ')} (ids or free text)`);
  return parts.join(' · ');
}

/** What the kind did while generating: a fit to a table, and for a kind that calls a model its requests (and cached
 * answers), tokens, cost and why it stopped early. */
export function generationText(generation) {
  if (!generation) return '';
  const out = [];
  if (generation.fitted) out.push(fittedText(generation.fitted));
  if (generation.requests !== undefined) {
    const requests = `${generation.requests} request${generation.requests === 1 ? '' : 's'}`;
    const cached = generation.cached ? ` (+${generation.cached} cached)` : '';
    const tokens = `${(generation.input_tokens ?? 0).toLocaleString()} tokens in, ${(generation.output_tokens ?? 0).toLocaleString()} out`;
    const parts = [`${requests}${cached}`, tokens, costText(generation.cost ?? 0)];
    if (generation.failed_requests) parts.push(`${generation.failed_requests} failed`);
    if (generation.unparseable_answer) parts.push(`${generation.unparseable_answer} unreadable`);
    if (generation.stopped) parts.push(STOP_REASONS[generation.stopped] || `stopped: ${generation.stopped}`);
    out.push(parts.join(' · '));
  }
  return out.join(' · ');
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

/** A 0 to 1 score as '96%', or '' when there is none. */
export const percentText = (value) => (typeof value === 'number' ? `${Math.round(value * 100)}%` : '');

const MODEL_LABELS = { synthetic: 'Trained on generated', real: 'Trained on real', real_plus_synthetic: 'Trained on both' };

/** The three models of a utility result as bars of its headline metric (macro F1, or R²), in a fixed order. */
export function utilityBars(utility) {
  if (!utility?.models) return [];
  return ['synthetic', 'real', 'real_plus_synthetic']
    .filter((name) => utility.models[name])
    .map((name) => {
      const model = utility.models[name];
      const value = typeof model[utility.metric] === 'number' ? model[utility.metric] : null;
      return {
        key: name,
        label: MODEL_LABELS[name],
        value: Math.max(value ?? 0, 0),
        display: value === null ? 'n/a' : value.toFixed(3),
        tip: `${(model.train_rows ?? 0).toLocaleString()} training rows${model.error ? `; ${model.error}` : ''}`,
      };
    });
}

/** One sentence on what a utility result says: how much of the real-only score generated rows alone reach, and what
 * adding them to real rows does. */
export function utilityVerdict(utility) {
  const m = utility?.models;
  const score = (name) => (typeof m?.[name]?.[utility.metric] === 'number' ? m[name][utility.metric] : null);
  const synthetic = score('synthetic');
  const real = score('real');
  const both = score('real_plus_synthetic');
  if (synthetic === null || real === null) return 'One of the models could not be trained; see the bars.';
  const alone = real > 0 ? `Generated rows alone reach ${Math.round((100 * synthetic) / real)}% of the real-only score` : `Generated rows alone score ${synthetic.toFixed(3)}`;
  if (both === null) return `${alone}.`;
  const change = both - real;
  const verb = Math.abs(change) < 0.005 ? 'leaves it unchanged' : `${change > 0 ? 'raises' : 'lowers'} it by ${Math.abs(change).toFixed(3)}`;
  return `${alone}; adding them to the real rows ${verb}.`;
}

/** Two runs' utility results side by side: one row per model with both scores and the change. `comparable` is false
 * (with a `reason`) when the runs were scored on different data or with a different metric, where a difference means
 * nothing. Either argument may be null (the run was never evaluated). */
export function compareUtility(a, b) {
  if (!a?.models || !b?.models) return { comparable: false, reason: 'Both runs need a utility evaluation first.', rows: [] };
  if (a.metric !== b.metric || a.dataset_id !== b.dataset_id || a.target !== b.target) {
    return { comparable: false, reason: 'The runs were evaluated against different data or targets, so their scores do not compare.', rows: [] };
  }
  const score = (u, name) => (typeof u.models[name]?.[u.metric] === 'number' ? u.models[name][u.metric] : null);
  const rows = ['synthetic', 'real', 'real_plus_synthetic']
    .filter((name) => a.models[name] || b.models[name])
    .map((name) => {
      const first = score(a, name);
      const second = score(b, name);
      return { key: name, label: MODEL_LABELS[name], first, second, change: first !== null && second !== null ? second - first : null };
    });
  return { comparable: true, reason: '', rows };
}

/** "+0.021", "-0.004", "0.000" or "n/a" for a score change. */
export function changeText(change) {
  if (change === null || change === undefined) return 'n/a';
  if (Math.abs(change) < 0.0005) return '0.000';
  return `${change > 0 ? '+' : '-'}${Math.abs(change).toFixed(3)}`;
}

/** What the editor header says about the exclusion list: "3 rows excluded" or '' when it is empty. */
export function exclusionText(count) {
  if (!count) return '';
  return `${count.toLocaleString('en-US')} ${count === 1 ? 'row' : 'rows'} excluded`;
}

/** Sentences under the text fidelity tiles: the real texts' own closeness as the yardstick, and the lengths. */
export function textFidelityNotes(metrics, held) {
  const out = [];
  const generated = metrics?.generated;
  if (generated && held) {
    out.push(`Real texts held out of the comparison are ${held.median.toFixed(2)} similar to their nearest real text (${Math.round(held.near_copies * 100)}% near copies); generated texts are ${generated.median.toFixed(2)} (${Math.round(generated.near_copies * 100)}%).`);
    if (generated.median > held.median + 0.1) out.push('Generated texts sit closer to the real ones than real texts do to each other: they may be paraphrases of them.');
  }
  const lengths = metrics?.lengths;
  if (lengths) out.push(`Length: ${lengths.generated.mean_words} words on average (real ${lengths.real.mean_words}).`);
  return out;
}

/** A row's fields as a short 'name: value' list for a spot-check card (long values cut). */
export function rowSummary(fields, limit = 160) {
  const text = Object.entries(fields || {}).map(([k, v]) => `${k}: ${v === null ? '—' : String(v)}`).join(' · ');
  return text.length > limit ? `${text.slice(0, limit - 1)}…` : text;
}
