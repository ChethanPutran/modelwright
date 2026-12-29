// Keeps the unsaved canvas as a saved pipeline of the project when it is run, so its runs belong to a pipeline that the
// Pipelines screen lists (ISS-0659). The first run creates the pipeline; a later run updates that same one.
//
// Each step the canvas saved carries `savedAs`, the pipeline's id. `link` is what the browser remembers of the last save:
// { id, revision, name, auto, sent, stored } - `auto` when Run made the pipeline, `sent` the document as the canvas had it
// and `stored` as the server kept it (a Training step's settings moved into a recipe).

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

const MAX_NAMED_STEPS = 3;

/** The name of a pipeline saved by Run: its steps in order. */
export function canvasName(stages) {
  const names = stages.map((s) => s.name || s.type);
  const more = names.length - MAX_NAMED_STEPS;
  return names.slice(0, MAX_NAMED_STEPS).join(' → ') + (more > 0 ? ` + ${more} more` : '');
}

/** The saved pipeline whose copy the whole canvas is, or null. Until 2026-12-29 Run on a saved pipeline copied it here, and
 * a browser may still hold such a copy. */
export function copiedFrom(stages) {
  const ids = new Set(stages.map((s) => s.definitionId || null));
  return ids.size === 1 ? [...ids][0] : null;
}

/** The link, when the canvas still holds a step of the pipeline it names. */
export const linkOf = (stages, link) => (link?.id && stages.some((s) => s.savedAs === link.id) ? link : null);

/** How many steps the canvas holds, when some of them are in no saved pipeline; else 0. */
export const unsavedSteps = (stages) => (stages.some((s) => !s.savedAs && !s.definitionId) ? stages.length : 0);

/** The document to store: a step that did not change keeps what the server made of it, so it gets no second recipe. */
export function documentToSave(document, link) {
  const sent = new Map((link.sent?.nodes || []).map((n) => [n.id, n]));
  const stored = new Map((link.stored?.nodes || []).map((n) => [n.id, n]));
  return {
    ...document,
    nodes: document.nodes.map((n) => (stored.has(n.id) && same(sent.get(n.id)?.settings, n.settings)
      ? { ...n, settings: stored.get(n.id).settings }
      : n)),
  };
}

/** Whether the linked pipeline was deleted, or edited elsewhere since: the canvas is then saved as a new one. */
const linkLost = (err) => [404, 409].includes(err?.httpStatus);

/**
 * Save the canvas and resolve to its new link. `name` is what the user typed (null when Run saves): naming a pipeline
 * that Run made renames it, and naming any other saves a new one.
 */
export async function saveCanvas({ stages, document, link, name = null, api }) {
  const known = linkOf(stages, link);
  if (known && (name === null || known.auto)) {
    try {
      if (name === null && same(document, known.sent)) {
        const { revision } = await api.getDefinition(known.id);
        if (revision === known.revision) return known;
      }
      const saved = await api.saveDefinition({
        id: known.id, name: name ?? known.name, document: documentToSave(document, known), revision: known.revision,
      });
      return linkFrom(saved, document, name === null && known.auto);
    } catch (err) {
      if (!linkLost(err)) throw err;
    }
  }
  return linkFrom(await api.createDefinition(name ?? canvasName(stages), document), document, name === null);
}

const linkFrom = (saved, sent, auto) => ({
  id: saved.id, revision: saved.revision, name: saved.name, auto, sent, stored: saved.document,
});

/** Run an open saved pipeline: the server runs what it stores, so edits are saved first. Null when saving them failed. */
export async function runSaved({ definition, dirty, save, run }) {
  const stored = dirty ? await save() : definition;
  return stored ? run(stored) : null;
}
