// The project's objects a create form's select may name as its `source` (FormField.source, GET /<area>/forms/create),
// each listed from its own endpoint as { value, label } options.
import { apiService } from './api';

const list = (data) => (Array.isArray(data) ? data : []);

export const FORM_SOURCES = {
  datasets: async () => list(await apiService.listDatasets()).map((d) => ({ value: d.id, label: [d.name || d.id, d.kind_short_label || d.kind, d.version].filter(Boolean).join(' · ') })),
  recipes: async () => list(await apiService.request('/recipes')).map((r) => ({ value: r.id, label: r.name || r.id })),
  pipelines: async () => list(await apiService.request('/pipelines/definitions')).map((p) => ({ value: p.id, label: p.name || p.id })),
  model_graphs: async () => list(await apiService.listModelGraphs()).map((g) => ({ value: g.id, label: g.name || g.id })),
  // Secret names only: the value is never returned by the API.
  secrets: async () => list(await apiService.request('/secrets')).map((x) => ({ value: x.name, label: x.name })),
  // Models written by the project's runs (the registry accepts no other file), one option per file.
  model_artifacts: async () => {
    const data = await apiService.request('/pipelines/artifacts', { params: { kind: 'model_path', limit: 200 } });
    const made = list(data?.artifacts).filter((a) => a.produced !== false);  // not the deployments and batch jobs that pass it on
    return [...new Map(made.map((a) => [a.uri, a])).values()].map((a) => ({
      value: a.uri,
      label: `${a.step_name || a.step_type} · ${a.pipeline_name || 'run'}${a.run_number ? ` #${a.run_number}` : ''}${a.tag ? ` · ${a.tag}` : ''}`,
    }));
  },
};

/** Options of every source the fields name: { source: options }. */
export async function loadFormSources(fields) {
  const names = new Set();
  const walk = (fs) => (fs || []).forEach((f) => { if (f.source) names.add(f.source); walk(f.item_fields); });
  walk(fields);
  const entries = await Promise.all([...names].filter((n) => FORM_SOURCES[n]).map(async (n) => [n, await FORM_SOURCES[n]()]));
  return Object.fromEntries(entries);
}
