// The repeats of a saved pipeline (document.repeats, D29 §11): groups of steps that run in rounds. Pure helpers that
// turn one into the values of its form (GET /pipelines/stages `repeat`) and back, and keep them true to the canvas.

import { catalogDefaults } from '../../../../components/ui/catalogFields.js';

/** The form's values for `repeat`, or the defaults for a new one. */
export function formFromRepeat(fields, repeat) {
  if (!repeat) return catalogDefaults(fields);
  const carry = repeat.carry?.[0];
  return {
    ...catalogDefaults(fields),
    name: repeat.name,
    steps: repeat.steps,
    until: repeat.until,
    max_rounds: repeat.max_rounds,
    best_value: repeat.best?.value || '',
    best_mode: repeat.best?.mode || 'max',
    patience: repeat.best?.patience ?? null,
    carry_source: carry?.source || '',
    carry_kind: carry?.kind || 'model',
    carry_target: carry?.target || '',
    fail_when_unmet: Boolean(repeat.fail_when_unmet),
  };
}

/** The repeat the form describes. The form edits one carried output; any further ones of `previous` are kept. */
export function repeatFromForm(values, id, previous = null) {
  const carried = values.carry_source && values.carry_target
    ? [{ ...previous?.carry?.[0], source: values.carry_source, kind: values.carry_kind, target: values.carry_target }]
    : [];
  return {
    id,
    name: (values.name || '').trim() || 'Repeat',
    steps: values.steps || [],
    until: (values.until || '').trim(),
    max_rounds: values.max_rounds,
    carry: [...carried, ...(previous?.carry?.slice(1) || [])],
    best: values.best_value?.trim()
      ? { value: values.best_value.trim(), mode: values.best_mode || 'max', patience: values.patience ?? null }
      : null,
    fail_when_unmet: Boolean(values.fail_when_unmet),
  };
}

/** What the form still needs before it can be kept. */
export function repeatProblem(values) {
  if (!values.steps?.length) return 'Choose the steps that run each round';
  if (!values.until?.trim()) return 'Say when to stop';
  if (!(values.max_rounds >= 1)) return 'Set how many rounds at most';
  return null;
}

/** An id no step and no other repeat has. */
export function newRepeatId(repeats, nodes) {
  const taken = new Set([...(repeats || []).map((r) => r.id), ...(nodes || []).map((n) => n.id)]);
  let n = 1;
  while (taken.has(`repeat-${n}`)) n += 1;
  return `repeat-${n}`;
}

/** The repeats without a removed step; a repeat left with no step goes too. */
export function withoutStep(repeats, id) {
  return (repeats || [])
    .map((r) => ({ ...r, steps: r.steps.filter((s) => s !== id), carry: (r.carry || []).filter((c) => c.source !== id && c.target !== id) }))
    .filter((r) => r.steps.length);
}

const NAME_ROOM = 12;

/** The canvas nodes, each member of a repeat saying so in the line under its name. */
export function markRepeated(nodes, repeats) {
  if (!repeats?.length) return nodes;
  return nodes.map((node) => {
    const repeat = repeats.find((r) => r.steps.includes(node.id));
    if (!repeat) return node;
    // The node has room for one short line.
    const name = repeat.name.length > NAME_ROOM ? `${repeat.name.slice(0, NAME_ROOM - 1)}…` : repeat.name;
    return { ...node, summary: `↻ ${name} ≤ ${repeat.max_rounds}` };
  });
}
