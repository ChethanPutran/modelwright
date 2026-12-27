// The guided project's state: the story told first, then the steps the user does in the app. Texts come from
// GET /onboarding/tour (`guided_project`). Creating the project reloads the app, so the progress is kept in this browser.
// Phases: 'closed' → 'story' (at `index`) → 'step' (at `index`) → 'finish' → 'closed'.
import { create } from 'zustand';

const KEY = 'modelwright.guidedProject';
const CLOSED = { phase: 'closed', guide: null, index: 0, progress: null };

const isProgress = (v) => Boolean(v) && typeof v.projectId === 'string' && typeof v.graphId === 'string'
  && Number.isInteger(v.index) && v.stages !== null && typeof v.stages === 'object';

/** The started guided project ({ projectId, graphId, stages, index, paused }), or null. */
export function readProgress(storage = window.localStorage) {
  try {
    const value = JSON.parse(storage.getItem(KEY) || 'null');
    return isProgress(value) ? value : null;
  } catch {
    return null; // storage disabled or a damaged value: nothing to continue
  }
}

export function writeProgress(progress, storage = window.localStorage) {
  try {
    if (progress) storage.setItem(KEY, JSON.stringify(progress));
    else storage.removeItem(KEY);
  } catch {
    /* storage disabled: the guide cannot continue after a reload */
  }
}

export const useGuideStore = create((set, get) => ({
  ...CLOSED,
  openStory: (guide) => set({ ...CLOSED, phase: 'story', guide }),
  /** Continue a started project at its step. */
  resume: (guide, progress) => {
    const index = Math.min(Math.max(progress.index, 0), guide.steps.length - 1);
    const next = { ...progress, index, paused: false };
    writeProgress(next);
    set({ phase: 'step', guide, index, progress: next });
  },
  goTo: (index) => {
    const { phase, guide, progress } = get();
    if (phase === 'story') {
      if (index >= 0 && index < guide.story.length) set({ index });
    } else if (phase === 'step' && index >= guide.steps.length) {
      writeProgress(null);
      set({ phase: 'finish' });
    } else if (phase === 'step' && index >= 0) {
      const next = { ...progress, index };
      writeProgress(next);
      set({ index, progress: next });
    }
  },
  /** Leave; a started project can be continued from the Help menu. */
  leave: () => {
    const { phase, progress } = get();
    if (phase === 'step') writeProgress({ ...progress, paused: true });
    set(CLOSED);
  },
}));
