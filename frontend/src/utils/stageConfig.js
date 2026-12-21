/**
 * Whether a catalog field applies to the current config: `showWhen` maps a
 * field key to the values for which this field is shown. An unset key counts
 * as that field's default (`fields` is the stage's field list).
 */
export const isFieldVisible = (field, config = {}, fields = []) => {
  if (!field.showWhen) return true;
  return Object.entries(field.showWhen).every(([key, values]) => {
    const current = config[key] ?? fields.find((f) => f.key === key)?.default ?? '';
    const wanted = values.map(String);
    // A multiselect value matches when any of its items does.
    return Array.isArray(current) ? current.some((v) => wanted.includes(String(v))) : wanted.includes(String(current));
  });
};

export const validateStageConfig = (stageDef, config) => {
  const errors = {};
  const allFields = [
    ...(stageDef.fields || []),
    ...(stageDef.advancedFields || []),
  ];

  allFields.filter((field) => isFieldVisible(field, config, allFields)).forEach((field) => {
    const v = config[field.key];
    if (field.required && (v === undefined || v === null || v === '')) {
      errors[field.key] = `${field.label} is required`;
    }
    if (field.type === 'number' && v !== undefined && v !== '') {
      const num = parseFloat(v);
      if (Number.isFinite(num)) {
        if (field.min !== undefined && num < field.min)
          errors[field.key] = `${field.label} must be at least ${field.min}`;
        if (field.max !== undefined && num > field.max)
          errors[field.key] = `${field.label} must be at most ${field.max}`;
      }
    }
  });

  return errors;
};

export const mergeStageDefaults = (stageDef, currentConfig = {}) => {
  const merged = { ...currentConfig };
  const allFields = [
    ...(stageDef.fields || []),
    ...(stageDef.advancedFields || []),
  ];

  allFields.forEach((field) => {
    const isEmpty =
      merged[field.key] === undefined ||
      merged[field.key] === null ||
      merged[field.key] === '';
    if (!isEmpty) return;

    if (field.default !== undefined) {
      merged[field.key] = field.default;
    } else if (field.type === 'select') {
      const opts = field.options || field.values || [];
      if (opts.length) merged[field.key] = opts[0];
    } else if (field.type === 'checkbox' || field.type === 'boolean') {
      merged[field.key] = false;
    } else if (field.type === 'slider') {
      merged[field.key] = field.default ?? 50;
    } else if (field.type === 'number') {
      merged[field.key] = field.default ?? 0;
    }
  });

  return merged;
};
/** A stage as the builder shows it on a step: when the catalog lists `stepFields` (the Training step), only those
 *  fields; the rest are a recipe's settings, edited in the recipe. Other stages are returned as they are. */
export function stepOnly(stage) {
  if (!stage?.stepFields) return stage;
  const keep = new Set(stage.stepFields);
  return {
    ...stage,
    fields: (stage.fields || []).filter((f) => keep.has(f.key)),
    advancedFields: (stage.advancedFields || []).filter((f) => keep.has(f.key)),
  };
}
