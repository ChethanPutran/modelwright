// Model Studio document store (d10 §2.2): the MGIR document plus undo/redo as Immer patches.
//
// Edit operations in mgirOps.js stay pure (package in, new package out). `record` reconciles the new package into an
// Immer draft of the old one, so only the paths that changed produce patches, unchanged subtrees keep their identity
// (structural sharing), and the history holds patch lists instead of whole-document snapshots.
import { create } from 'zustand';
import { applyPatches, enablePatches, produceWithPatches } from 'immer';

enablePatches();

export const HISTORY_LIMIT = 200;

const isPlain = (value) => value !== null && typeof value === 'object';

/** Make `draft` equal to `next`, touching only what differs. */
export const reconcile = (draft, next) => {
  if (Array.isArray(draft) !== Array.isArray(next)) return false;
  if (Array.isArray(next)) {
    if (draft.length > next.length) draft.length = next.length;
    next.forEach((value, i) => {
      if (i >= draft.length) draft.push(value);
      else if (isPlain(draft[i]) && isPlain(value)) {
        if (!reconcile(draft[i], value)) draft[i] = value;
      } else if (draft[i] !== value) draft[i] = value;
    });
    return true;
  }
  Object.keys(draft).forEach((k) => {
    if (!Object.prototype.hasOwnProperty.call(next, k)) delete draft[k];
  });
  Object.entries(next).forEach(([k, value]) => {
    const current = draft[k];
    if (isPlain(current) && isPlain(value)) {
      if (!reconcile(current, value)) draft[k] = value;
    } else if (current !== value || !Object.prototype.hasOwnProperty.call(draft, k)) draft[k] = value;
  });
  return true;
};

/** The package after the change (sharing unchanged parts with `prev`) and the history entry, or null if equal. */
export const record = (prev, next) => {
  if (prev === next) return { pkg: prev, entry: null };
  const [pkg, redo, undo] = produceWithPatches(prev, (draft) => {
    reconcile(draft, next);
  });
  return { pkg, entry: redo.length ? { redo, undo } : null };
};

const push = (list, entry) => (entry ? [...list.slice(-(HISTORY_LIMIT - 1)), entry] : list);

export const createStudioStore = (initialDoc) =>
  create((set, get) => ({
    /** { graphId, pkg, dirty } or null before the catalog loads. */
    doc: initialDoc,
    past: [],
    future: [],
    /** The package when a gesture (a node drag) started; its changes become one history entry when it ends. */
    gestureBase: null,

    /** Replace the document and clear the history (open, new, template). */
    load: (doc) => set({ doc, past: [], future: [], gestureBase: null }),

    /** One undoable edit: `fn(pkg)` returns the new package. */
    commit: (fn) => {
      const { doc, past } = get();
      if (!doc) return;
      const { pkg, entry } = record(doc.pkg, fn(doc.pkg));
      if (!entry) return;
      set({ doc: { ...doc, pkg, dirty: true }, past: push(past, entry), future: [] });
    },

    /** A change inside a gesture: applied now, recorded by endGesture. */
    replace: (fn) => {
      const { doc } = get();
      if (doc) set({ doc: { ...doc, pkg: fn(doc.pkg), dirty: true } });
    },
    beginGesture: () => {
      const { doc } = get();
      if (doc) set({ gestureBase: doc.pkg });
    },
    endGesture: () => {
      const { doc, past, gestureBase } = get();
      if (!doc || !gestureBase) return;
      const { pkg, entry } = record(gestureBase, doc.pkg);
      set(
        entry
          ? { doc: { ...doc, pkg }, past: push(past, entry), future: [], gestureBase: null }
          : { gestureBase: null },
      );
    },

    /** A view change (which definition is shown): not undoable and not an unsaved change. */
    view: (fn) => {
      const { doc } = get();
      if (doc) set({ doc: { ...doc, pkg: fn(doc.pkg) } });
    },
    /** A change made by someone else in the live room: not undoable and not an unsaved change. */
    remote: (fn) => {
      const { doc } = get();
      if (doc) set({ doc: { ...doc, pkg: fn(doc.pkg) } });
    },
    /** Document metadata after save or delete. */
    setMeta: (meta) => {
      const { doc } = get();
      if (doc) set({ doc: { ...doc, ...meta } });
    },

    undo: () => {
      get().endGesture();
      const { doc, past, future } = get();
      if (!doc || !past.length) return;
      const entry = past[past.length - 1];
      set({ doc: { ...doc, pkg: applyPatches(doc.pkg, entry.undo), dirty: true }, past: past.slice(0, -1), future: [entry, ...future] });
    },
    redo: () => {
      const { doc, past, future } = get();
      if (!doc || !future.length) return;
      const [entry, ...rest] = future;
      set({ doc: { ...doc, pkg: applyPatches(doc.pkg, entry.redo), dirty: true }, past: [...past, entry], future: rest });
    },
  }));
