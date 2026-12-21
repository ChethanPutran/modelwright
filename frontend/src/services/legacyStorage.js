// Browser state saved before the rename to Modelwright lives under `llmPlatform.*` keys. This module moves it to
// `modelwright.*` once, so signed-in tokens, the chosen project and per-screen state survive the rename. main.jsx
// imports it first, before any module reads storage.

export const LEGACY_PREFIX = 'llmPlatform.';
export const STORAGE_PREFIX = 'modelwright.';

/** Move every `llmPlatform.*` key of `storage` to `modelwright.*` (a value already under the new key wins). */
export function migrateLegacyKeys(storage) {
  if (!storage) return 0;
  const legacy = [];
  for (let i = 0; i < storage.length; i += 1) {
    const key = storage.key(i);
    if (key && key.startsWith(LEGACY_PREFIX)) legacy.push(key);
  }
  for (const key of legacy) {
    const renamed = STORAGE_PREFIX + key.slice(LEGACY_PREFIX.length);
    if (storage.getItem(renamed) == null) storage.setItem(renamed, storage.getItem(key));
    storage.removeItem(key);
  }
  return legacy.length;
}

if (typeof window !== 'undefined') {
  for (const name of ['localStorage', 'sessionStorage']) {
    try {
      migrateLegacyKeys(window[name]);
    } catch (error) {
      // Storage can be disabled (private mode, blocked cookies); the app then starts with defaults.
      console.warn(`Could not move saved ${name} keys to the Modelwright names`, error);
    }
  }
}
