// Short names for stored artifacts. A run writes its output to a folder named by a job id, which says nothing on a
// screen: such an artifact is named after the run that made it, or by the first characters of the id.

const UUID = /^[0-9a-f]{8}-[0-9a-f-]{27}$/i;

/** The last part of a path or URL. */
export const lastPart = (uri) => String(uri || '').replace(/[\\/]+$/, '').split(/[\\/]/).pop() || String(uri || '');

/** Whether the artifact's folder is named by an id only. */
export const isUnnamed = (uri) => UUID.test(lastPart(uri));

/** "house_prices.csv", or "edd419d1" for a folder named by an id. */
export const shortUri = (uri) => (isUnnamed(uri) ? lastPart(uri).slice(0, 8) : lastPart(uri));

/** The model an evaluation report is about: "house-prices v1", a policy by its environment, else what identifies the unregistered one. */
export const reportTitle = (s) => (
  s.model_name ? `${s.model_name}${s.model_version ? ` v${s.model_version}` : ''}`
    : s.task === 'policy' ? `Policy for ${s.dataset_name}` : `Unregistered model ${shortUri(s.model_uri)}`
);

/**
 * Names for the artifacts of the list: { uri: "Train · run #7" } for each folder named by an id. The same model is listed
 * once for the step that made it and again for each step that passed it on (an evaluation), so the oldest entry names it.
 */
export function makerNames(artifacts) {
  const makers = {};
  (artifacts || []).filter((a) => isUnnamed(a.uri) && a.run_number != null).forEach((a) => {
    const known = makers[a.uri];
    if (!known || String(a.started_at) < String(known.started_at)) makers[a.uri] = a;
  });
  return Object.fromEntries(Object.entries(makers).map(([uri, a]) => [uri, `${a.step_name || a.node_id} · run #${a.run_number}`]));
}
