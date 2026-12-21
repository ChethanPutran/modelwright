// Which revision of a recipe the editor shows (GET /recipes/{id}?revision=): a past one is read only.

/** True when `recipe` (the API's Recipe) is a past revision rather than the newest one. */
export function isPastRevision(recipe) {
  if (!recipe) return false;
  const current = Number(recipe.current_revision ?? recipe.revision);
  return Number(recipe.revision) < current;
}

/** The revision picker's choices: the revisions that can be opened, newest first, the newest named as such. */
export function revisionChoices(recipe) {
  const current = Number(recipe?.current_revision ?? recipe?.revision);
  return (recipe?.revisions || [])
    .filter((r) => r.viewable)
    .map((r) => ({ id: String(r.revision), label: r.revision === current ? `Revision ${r.revision} (latest)` : `Revision ${r.revision}` }));
}

/** The settings, bindings and stages of a past revision as a save body: saving it makes it the newest revision. */
export function restoreBody(recipe, bindingKeys) {
  return {
    ...Object.fromEntries(bindingKeys.map((k) => [k, recipe[k] ?? null])),
    settings: recipe.settings || {},
    yaml: null,
    stages: recipe.stages || {},
  };
}
