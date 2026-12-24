// Pure helpers of the Settings form: which edited values to send, and the backend's validation errors by field key.
// Limits are not checked here: the backend validates (PATCH /settings/runtime) and its 422 names the field.

// The edited values of editable fields that differ from the value in effect ({ KEY: value }): numbers for number fields,
// true / false for a boolean, the chosen value for a choice (a choice is compared with a value waiting for a restart).
export function changedValues(fields, drafts) {
  const changes = {};
  for (const field of fields) {
    if (!field.editable || !(field.key in drafts)) continue;
    if (field.type === 'boolean') {
      if (Boolean(drafts[field.key]) !== Boolean(field.value)) changes[field.key] = Boolean(drafts[field.key]);
      continue;
    }
    if (field.type === 'choice') {
      if (drafts[field.key] !== (field.pending ?? field.value)) changes[field.key] = drafts[field.key];
      continue;
    }
    if (field.type === 'text') {
      if (String(drafts[field.key]) !== String(field.value ?? '')) changes[field.key] = String(drafts[field.key]).trim();
      continue;
    }
    if (field.type === 'list') {
      const items = String(drafts[field.key]).split('\n').map((v) => v.trim()).filter(Boolean);
      if (items.join('\n') !== (field.value || []).join('\n')) changes[field.key] = items;
      continue;
    }
    const text = String(drafts[field.key]).trim();
    const value = text === '' ? NaN : Number(text);
    if (value !== field.value) changes[field.key] = Number.isNaN(value) ? text : value;
  }
  return changes;
}

// FastAPI's 422 body ({ detail: [{ loc: ['body', KEY], msg }] }) as { KEY: message }; other errors under '' .
export function fieldErrors(err) {
  const detail = err?.detail;
  if (!Array.isArray(detail)) {
    return { '': typeof detail === 'string' ? detail : err?.message || 'Request failed' };
  }
  const errors = {};
  for (const item of detail) {
    const loc = Array.isArray(item?.loc) ? item.loc : [];
    const key = loc.length > 1 ? String(loc[loc.length - 1]) : '';
    errors[key] = errors[key] ? `${errors[key]}; ${item.msg}` : String(item?.msg || 'Invalid value');
  }
  return errors;
}

// The value a field has on screen: the edit when there is one, else a value waiting for a restart, else the one in effect.
export function screenValue(field, drafts) {
  if (field.key in drafts) return field.type === 'boolean' ? Boolean(drafts[field.key]) : drafts[field.key];
  return field.pending ?? field.value;
}

// Whether a field applies: every setting its `visible_when` names has one of the listed values on screen. A rule that
// names a setting the catalog does not have is ignored.
export function isVisible(field, byKey, drafts) {
  return Object.entries(field.visible_when || {}).every(
    ([key, values]) => !byKey[key] || values.includes(screenValue(byKey[key], drafts)),
  );
}

// Why a hidden field is hidden, e.g. "Used when Run steps on is Shared workers (Redis queue)".
export function visibilityNote(field, byKey) {
  const parts = Object.entries(field.visible_when || {}).filter(([key]) => byKey[key]).map(([key, values]) => {
    const control = byKey[key];
    const label = (v) => (control.options || []).find((o) => o.value === v)?.label
      || (typeof v === 'boolean' ? (v ? 'on' : 'off') : String(v));
    return `${control.label} is ${values.map(label).join(' or ')}`;
  });
  return parts.length ? `Used when ${parts.join(' and ')}.` : '';
}

// Search across every section: fields whose label, variable, help or group title holds every word of the query,
// as [{ section, group, fields }] in catalog order.
export function searchSettings(sections, query) {
  const words = String(query || '').toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  const out = [];
  for (const section of sections) {
    for (const group of section.groups) {
      const fields = group.fields.filter((field) => {
        const text = [field.label, field.key, field.help, group.title, section.label].join(' ').toLowerCase();
        return words.every((w) => text.includes(w));
      });
      if (fields.length) out.push({ section, group, fields });
    }
  }
  return out;
}

// The ids of sections that hold an unsaved change.
export function sectionsWithChanges(sections, changes) {
  return new Set(
    sections.filter((s) => s.groups.some((g) => g.fields.some((f) => f.key in changes))).map((s) => s.id),
  );
}

// A group's fields split for the screen: `shown` (basic ones, plus advanced ones while the group is opened or while one
// has an edit, an error or a saved value waiting for a restart) and `folded` (the advanced ones left behind the toggle).
export function splitAdvanced(fields, { open = false, drafts = {}, errors = {} } = {}) {
  const shown = [];
  const folded = [];
  for (const field of fields) {
    const busy = field.key in drafts || field.key in errors || (field.pending !== null && field.pending !== undefined);
    (field.advanced && !open && !busy ? folded : shown).push(field);
  }
  return { shown, folded };
}

// Saved values that wait for an API restart, as [{ section, field }] in catalog order.
export function waitingForRestart(sections) {
  return sections.flatMap((section) => section.groups.flatMap((g) => g.fields)
    .filter((field) => field.pending !== null && field.pending !== undefined)
    .map((field) => ({ section, field })));
}
