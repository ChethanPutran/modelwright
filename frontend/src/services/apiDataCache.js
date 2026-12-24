// What the screens last loaded, kept in memory so a screen you come back to draws at once and refreshes behind it
// (useApiData). Kept per project, emptied when the token changes (another user), never written to the browser's
// storage, and gone when the page is reloaded. A request named by a string is kept up to MAX_ENTRIES (the oldest go
// first); one named by its load function lives as long as that function does.
import { getProjectId } from './project.js';

export const MAX_ENTRIES = 300;

const byName = new Map(); // `${project}|${name}` -> data
let byFunction = new WeakMap(); // load function -> Map(project -> data)

const project = () => getProjectId();

/** The data last loaded for this request in this project, or undefined. */
export function cachedData(id) {
  if (!id) return undefined;
  if (typeof id === 'function') return byFunction.get(id)?.get(project());
  return byName.get(`${project()}|${id}`);
}

/** Remember `data` as the last answer to this request. */
export function rememberData(id, data) {
  // Only real answers (an object or a list): a loader that has nothing to load answers null, 0 or '' and is not a result.
  if (!id || data === null || typeof data !== 'object') return;
  if (typeof id === 'function') {
    const perProject = byFunction.get(id) || new Map();
    perProject.set(project(), data);
    byFunction.set(id, perProject);
    return;
  }
  const key = `${project()}|${id}`;
  byName.delete(key); // re-insert, so the entry counts as the newest
  byName.set(key, data);
  while (byName.size > MAX_ENTRIES) byName.delete(byName.keys().next().value);
}

/** Forget everything (the signed-in user changed). */
export function clearApiDataCache() {
  byName.clear();
  byFunction = new WeakMap();
}
