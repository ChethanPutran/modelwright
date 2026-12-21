// useState that survives a page refresh (localStorage), kept per project. A corrupt or
// unexpected stored value falls back to `initial` instead of crashing.

import { useEffect, useState } from 'react';
import { STORAGE_PREFIX } from '../services/legacyStorage.js';
import { projectStorageKey } from '../services/project.js';

export { STORAGE_PREFIX };

const read = (key, initial, validate) => {
  try {
    const raw = window.localStorage.getItem(STORAGE_PREFIX + projectStorageKey(key));
    if (raw == null) return initial;
    const value = JSON.parse(raw);
    return !validate || validate(value) ? value : initial;
  } catch {
    return initial;
  }
};

/** Read a stored value outside a component (another screen's state); `initial` when missing or invalid. */
export const readPersistentState = read;

/** Store a value for `key` outside a component, e.g. to hand the pipeline canvas a pipeline before navigating there. */
export const writePersistentState = (key, value) => {
  try {
    window.localStorage.setItem(STORAGE_PREFIX + projectStorageKey(key), JSON.stringify(value));
  } catch {
    // storage full or disabled: the target screen starts from its own initial value
  }
};

export const usePersistentState = (key, initial, validate) => {
  const [value, setValue] = useState(() => read(key, initial, validate));
  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_PREFIX + projectStorageKey(key), JSON.stringify(value));
    } catch {
      // storage full or disabled: keep working in memory
    }
  }, [key, value]);
  return [value, setValue];
};

export const clearPersistentState = () => {
  try {
    Object.keys(window.localStorage)
      .filter((k) => k.startsWith(STORAGE_PREFIX))
      .forEach((k) => window.localStorage.removeItem(k));
  } catch {
    // ignore
  }
};
