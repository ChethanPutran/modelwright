// Helpers for stage-catalog-style fields (GET /pipelines/stages, export format options) used outside the builder.

/** A field's value key: `key` in the stage catalog, `name` in some contracts. */
export const fieldKey = (f) => f.key ?? f.name;

/** A field's label: its `label`, else its key as words. */
export const fieldLabel = (f) => f.label ?? String(fieldKey(f)).replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase());

/** Initial values: each field's catalog default. */
export const catalogDefaults = (fields) =>
  Object.fromEntries(fields.filter((f) => f.default !== undefined && f.default !== null).map((f) => [fieldKey(f), f.default]));

/**
 * The fields of a form that starts a stage as a job of its own: without the settings of a pipeline step
 * (`pipelineOnly`), and with those of some model kinds (`modelKinds`) only once a model is chosen that takes them.
 * A model whose kind is unknown (a typed path, `hf://…`) shows them all. `jobHelperText` replaces a help text that
 * speaks of the step before.
 */
export const jobFields = (fields, model, artifacts) => {
  const kind = artifacts.find((a) => a.uri === model && a.model_kind)?.model_kind;
  return fields.filter((f) => !f.pipelineOnly && (!f.modelKinds || (Boolean(model) && (!kind || f.modelKinds.includes(kind)))))
    .map((f) => (f.jobHelperText ? { ...f, helperText: f.jobHelperText } : f));
};

/** The values of the shown fields only, so a hidden setting is not sent. */
export const shownValues = (fields, values) => Object.fromEntries(fields.map(fieldKey).filter((k) => k in values).map((k) => [k, values[k]]));
