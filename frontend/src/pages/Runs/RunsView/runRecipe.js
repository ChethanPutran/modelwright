// What the Runs screen says about the recipe that configured a run: RunDetail's recipe_binding ({ id, revision,
// requested }) and, when it loaded, the recipe as it is now (GET /recipes/{id}: name, revision).

/**
 * The run's recipe in words, or null when no recipe configured the run.
 * `current` is the recipe now (null while it loads); `missing` says it could not be found (deleted).
 * Returns { name, used, requested, newer, missing }: `used` the revision the run took, `requested` how the step asked
 * for it ("latest" or "revision N"), `newer` the recipe's current revision when it is past the one used.
 */
export function recipeFacts(binding, current, missing = false) {
  if (!binding?.id) return null;
  const used = Number(binding.revision);
  const pinned = binding.requested != null && binding.requested !== 'latest';
  const now = Number(current?.revision);
  return {
    name: current?.name || binding.id,
    used,
    requested: pinned ? (binding.requested === 'pinned' ? 'pinned' : `revision ${binding.requested} pinned`) : 'latest when it started',
    newer: Number.isFinite(now) && now > used ? now : null,
    missing: Boolean(missing),
  };
}

/** "Recipe resnet-ft · revision 7 (latest when it started) · revision 9 is newer" for the run's subtitle. */
export function recipeText(facts) {
  if (!facts) return '';
  return [
    `Recipe ${facts.name}`,
    `revision ${facts.used} (${facts.requested})`,
    facts.missing ? 'the recipe was deleted' : facts.newer ? `revision ${facts.newer} is newer` : null,
  ].filter(Boolean).join(' · ');
}

/** The recipe editor at the revision the run used (read only when it is not the newest). */
export function recipeLink(binding) {
  return `/recipes/${encodeURIComponent(binding.id)}?revision=${encodeURIComponent(binding.revision)}`;
}

/** The rerun request that repeats the run with the same recipe revision: every step runs again. */
export const RERUN_SAME_RECIPE = Object.freeze({ reuse_completed_steps: false });
