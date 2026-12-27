// Which generated pictures of a run to show, and the choices between them (RunPictures.jsx).

/** The picture asked for by its URL, or the newest one. */
export const chosenPicture = (pictures, url) =>
  (pictures || []).find((p) => p.content_url === url) || (pictures || []).at(-1) || null;

/** One option per picture; the step's name is added only when several steps of the run made pictures. */
export function pictureOptions(pictures) {
  const several = new Set(pictures.map((p) => p.node_id)).size > 1;
  return pictures.map((p) => ({ id: p.content_url, label: several ? `${p.step_name} · ${p.step}` : `Step ${p.step}` }));
}
