// The automation editor's draft (pure functions, tested without React).

/**
 * The open draft after the list's switch changed an automation: its new state and revision, with the edits kept. The
 * switch raises the revision by one; a larger step means someone else saved too, so the old revision stays and Save
 * reports the conflict.
 */
export const withToggle = (draft, saved) => (draft?.id !== saved.id ? draft : {
  ...draft,
  enabled: saved.enabled,
  revision: saved.revision === draft.revision + 1 ? saved.revision : draft.revision,
});
