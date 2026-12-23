// Pure helpers of the Access dialog (D26 §5, ISS-0552): which deployment-stage fields a running deployment can change,
// their values as the form shows them, and the changes to send to PATCH .../policy.

const sameList = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const origins = (value) => (Array.isArray(value) ? value : String(value ?? '').split(',')).map((s) => String(s).trim()).filter(Boolean);

/** The deployment stage's catalog fields named in `policy` (the server says which settings can change), in catalog order. */
export function policyFields(catalog, policy) {
  const stages = catalog?.stages || catalog || [];
  const stage = Array.isArray(stages) ? stages.find((s) => s.id === 'deployment') : null;
  const names = new Set(Object.keys(policy || {}));
  return [...(stage?.fields || []), ...(stage?.advancedFields || [])].filter((f) => names.has(f.key));
}

/** A field is shown when every condition of its `showWhen` on another policy setting holds (target conditions are
 * the server's: it offers no policy for a cloud endpoint). */
export function policyFieldShown(field, values) {
  return Object.entries(field.showWhen || {}).every(([key, allowed]) => !(key in values) || allowed.includes(values[key]));
}

/** The form's values: the policy, with the CORS origins as one comma-separated line. */
export function policyValues(policy) {
  const values = { ...(policy || {}) };
  if (Array.isArray(values.cors_origins)) values.cors_origins = values.cors_origins.join(', ');
  return values;
}

/** The settings that differ from `policy` (what PATCH .../policy is sent); empty numbers are left out. */
export function policyChanges(policy, values) {
  const changes = {};
  for (const [key, before] of Object.entries(policy || {})) {
    const after = values[key];
    if (key === 'cors_origins') {  // an empty line clears them
      if (!sameList(origins(before), origins(after))) changes[key] = origins(after);
    } else if (after === null || after === undefined || after === '') {
      continue;
    } else if (after !== before) {
      changes[key] = after;
    }
  }
  return changes;
}
