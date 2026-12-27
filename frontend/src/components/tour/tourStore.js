// The product tour's state, shared by the shell (which shows the sidebar a step points into), the Help menu and the
// "New here?" card (which start it) and <ProductTour> (which draws it). Texts come from GET /onboarding/tour.
// Phases: 'closed' → 'welcome' → 'step' (at `index`) → 'finish' → 'closed'.
import { create } from 'zustand';

// Steps that point into the toolbar; every other step points into the sidebar.
const TOOLBAR_TARGETS = ['notifications'];

/**
 * The steps in one list: each section, then its features. `section` names the section on both; `showsPage` marks a
 * feature whose own page is open, so that the page stays visible and its controls are marked.
 */
export const flattenSteps = (tour) => (tour?.steps || []).flatMap((s) => (s.features?.length
  ? [{ ...s, section: s.title }, ...s.features.map((f) => ({ ...f, section: s.title, showsPage: Boolean(f.page) }))]
  : [s]));

export const currentStep = (state) => (state.phase === 'step' ? state.steps[state.index] : null);

/** Whether a phone must open the sidebar: the step points into it and does not show a page the sidebar would cover. */
export const pointsIntoSidebar = (state) => {
  const step = currentStep(state);
  return Boolean(step) && !step.showsPage && !TOOLBAR_TARGETS.includes(step.target);
};

const CLOSED = { phase: 'closed', tour: null, steps: [], index: 0, projectOpen: false };

export const useTourStore = create((set) => ({
  ...CLOSED,
  /** Show the welcome screen, unless the tour is already on screen. */
  open: (tour, projectOpen) => set((s) => {
    const steps = flattenSteps(tour);
    return s.phase === 'closed' && steps.length ? { phase: 'welcome', tour, steps, index: 0, projectOpen } : s;
  }),
  /** Welcome → first step → … → last step → completion screen. */
  next: () => set((s) => {
    if (s.phase === 'welcome') return { phase: 'step', index: 0 };
    if (s.phase !== 'step') return s;
    return s.index < s.steps.length - 1 ? { index: s.index + 1 } : { phase: 'finish' };
  }),
  /** To the first step after the current section, or the completion screen when it is the last one. */
  skipSection: () => set((s) => {
    const section = currentStep(s)?.section;
    if (!section) return s;
    const after = s.steps.findIndex((step, i) => i > s.index && step.section !== section);
    return after < 0 ? { phase: 'finish' } : { index: after };
  }),
  previous: () => set((s) => (s.phase === 'step' && s.index > 0 ? { index: s.index - 1 } : s)),
  close: () => set(CLOSED),
}));
