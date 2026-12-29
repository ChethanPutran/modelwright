// Where each object of the lineage strip (GET /pipelines/lineage/strip) opens. Pure, so it can be tested without React.
import { objectPath } from '../../navigation/objectRoutes.js';

const REF_KIND = { data: 'dataset', graph: 'model_graph', run: 'run', deployment: 'deployment' };

const lineagePath = (uri) => (uri ? `/lineage?uri=${encodeURIComponent(uri)}` : null);

/** The object's own page; the Lineage screen for an artifact without one (an unregistered model); null for the object itself. */
export function stripLink(kind, item) {
  if (item.current) return null;
  if (!item.id) return lineagePath(item.uri);
  if (kind === 'model') return objectPath({ kind: 'model_version', id: `${item.id}:${item.version}` });
  return objectPath({ kind: REF_KIND[kind], id: item.id });
}

/** The Lineage screen of the strip: of the object itself when it is an artifact, else of the first model on it. */
export function fullLineagePath(stages) {
  const artifacts = (stages || []).flatMap((s) => s.items).filter((i) => i.uri);
  const model = (stages || []).find((s) => s.kind === 'model')?.items[0];
  return lineagePath((artifacts.find((i) => i.current) || model)?.uri);
}
