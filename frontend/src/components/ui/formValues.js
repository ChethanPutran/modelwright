// Values of a backend-described create form (GET /<area>/forms/create; FormField: key, type, default, required,
// item_fields). Keys may be dotted ('objective.metric'): the request body nests them.

const isEmpty = (v) => v === undefined || v === null || v === '' || (Array.isArray(v) && v.length === 0);

/** Whether a field applies to the current values (its `show_when`: { formKey: [allowed values] }). A field that does
 *  not apply is hidden and not required; its default is still sent. */
export const applies = (field, values) => Object.entries(field.show_when || {}).every(([key, allowed]) => allowed.includes(values?.[key]));

/** The form's starting values: each field's default. */
export function initialValues(fields) {
  const values = {};
  for (const f of fields || []) {
    if (f.default !== undefined && f.default !== null) values[f.key] = f.default;
  }
  return values;
}

/** Labels of the required fields left empty (a rows field also needs each row's required fields). */
export function missingRequired(fields, values) {
  const missing = [];
  for (const f of fields || []) {
    if (!applies(f, values)) continue;
    const v = values?.[f.key];
    if (f.type === 'rows') {
      if (f.required && isEmpty(v)) missing.push(f.label);
      (v || []).forEach((row, i) => {
        for (const label of missingRequired(f.item_fields, row)) missing.push(`${f.label} ${i + 1}: ${label}`);
      });
    } else if (f.required && isEmpty(v)) {
      missing.push(f.label);
    }
  }
  return missing;
}

/** The request body: empty optional values left out, dotted keys nested, rows cleaned the same way. */
export function toBody(fields, values) {
  const body = {};
  for (const f of fields || []) {
    let v = values?.[f.key];
    if (f.type === 'rows') v = (v || []).map((row) => toBody(f.item_fields, row));
    if (isEmpty(v) && !f.required) continue;
    const path = f.key.split('.');
    let target = body;
    for (const part of path.slice(0, -1)) target = target[part] ??= {};
    target[path[path.length - 1]] = v;
  }
  return body;
}
