// A stage input can be an upstream output (`@stage:<id>:<name>`), an uploaded dataset's path, or a path typed by
// hand (a model or dataset that was put under the runtime folder outside the platform).

export const SERVER_PATH = '__server_path__';

/** True when `value` is none of: empty, an `@stage:` reference, an upstream output value or an uploaded dataset path. */
export function isTypedPath(value, { artifacts = [], datasets = [] } = {}) {
  if (!value || typeof value !== 'string') return false;
  if (value === SERVER_PATH) return true;
  if (value.startsWith('@stage:')) return false;
  if (artifacts.some((a) => a.value === value)) return false;
  if (datasets.some((d) => d.path === value)) return false;
  return true;
}
