// Settings of a run laid out for the comparison: nested objects become one row per leaf ("additional_params.learning_rate"),
// and a value that differs from the reference run is split into the part both share and the part that changed, as a
// code diff marks it. Pure functions, no React.

const isPlain = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);

/** { a: 1, b: { c: 2, d: { e: 3 } } } → { a: 1, 'b.c': 2, 'b.d.e': 3 }. An empty object is kept as its own value, arrays stay whole. */
export function flattenSettings(settings, prefix = '') {
  const out = {};
  Object.entries(settings || {}).forEach(([k, v]) => {
    const key = prefix ? `${prefix}.${k}` : k;
    if (isPlain(v) && Object.keys(v).length) Object.assign(out, flattenSettings(v, key));
    else out[key] = v;
  });
  return out;
}

/** The top-level setting a flattened key belongs to, and the rest of the path ('' for a top-level setting). */
export const splitKey = (key) => {
  const i = key.indexOf('.');
  return i < 0 ? [key, ''] : [key.slice(0, i), key.slice(i + 1)];
};

/** `text` as [{ text, changed }] against `other`: the shared start and end stay plain, what lies between is marked. */
export function changedSegments(text, other) {
  const a = String(text);
  const b = String(other);
  if (a === b) return [{ text: a, changed: false }];
  let head = 0;
  while (head < a.length && head < b.length && a[head] === b[head]) head += 1;
  let tail = 0;
  while (tail < a.length - head && tail < b.length - head && a[a.length - 1 - tail] === b[b.length - 1 - tail]) tail += 1;
  const parts = [
    { text: a.slice(0, head), changed: false },
    { text: a.slice(head, a.length - tail), changed: true },
    { text: a.slice(a.length - tail), changed: false },
  ];
  return parts.filter((p) => p.text);
}
