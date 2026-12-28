// The guided project's state: the choice of a project, its story, then the steps the user does in the app. Texts come from
// GET /onboarding/tour (`guided_projects`). Creating the project reloads the app, so the progress is kept in this browser.
// Phases: 'closed' → 'choose' → 'story' (at `index`) → 'step' (at `index`) → 'finish' → 'closed'.
import { create } from 'zustand';

const KEY = 'modelwright.guidedProject';
const FIRST_GUIDE = 'hidden_planets'; // the only one when progress was kept without its id
const CLOSED = { phase: 'closed', guides: [], guide: null, index: 0, progress: null };

const isProgress = (v) => Boolean(v) && typeof v.projectId === 'string' && (v.graphId === null || typeof v.graphId === 'string')
  && Number.isInteger(v.index) && v.stages !== null && typeof v.stages === 'object';

/**
 * The started guided project, or null: { guideId, projectId, graphId, stages, materials, objects, index, paused }.
 * `objects` are what the user made so far, by name (see `stepState`).
 */
export function readProgress(storage = window.localStorage) {
  try {
    const value = JSON.parse(storage.getItem(KEY) || 'null');
    return isProgress(value) ? { guideId: FIRST_GUIDE, materials: {}, objects: {}, ...value } : null;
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
  openChoice: (guides) => set({ ...CLOSED, phase: 'choose', guides }),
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
  /** Keep what the user made, for the later steps that open it or fill it in. */
  remember: (found) => {
    const { phase, progress } = get();
    if (phase !== 'step' || Object.entries(found).every(([k, v]) => progress.objects[k] === v)) return;
    const next = { ...progress, objects: { ...progress.objects, ...found } };
    writeProgress(next);
    set({ progress: next });
  },
  /** Leave; a started project can be continued from the Help menu. */
  leave: () => {
    const { phase, progress } = get();
    if (phase === 'step') writeProgress({ ...progress, paused: true });
    set(CLOSED);
  },
}));
