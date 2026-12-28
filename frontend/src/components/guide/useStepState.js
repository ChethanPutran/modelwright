// Follows whether the guided step on screen is done, by looking at the project again and again. What the user made is
// remembered with the progress, for the steps that open it or fill it in.
import { useEffect, useState } from 'react';
import { loadFacts } from './guideFacts.js';
import { stepState } from './guideSteps.js';
import { useGuideStore } from './guideStore.js';

const CANVAS_LOOK_MS = 1000; // the unsaved canvas is kept in this browser
const PROJECT_LOOK_MS = 3000;
const NOTHING = { step: null, done: false, failed: false };

export function useStepState(step) {
  const waitsFor = step.done_when;
  const [seen, setSeen] = useState(NOTHING);
  useEffect(() => {
    if (!waitsFor) return undefined;
    const lookMs = waitsFor.endsWith('_added') ? CANVAS_LOOK_MS : PROJECT_LOOK_MS;
    let cancelled = false;
    let timer = 0;
    const look = async () => {
      try {
        const { progress, remember } = useGuideStore.getState();
        const facts = await loadFacts(waitsFor, progress?.objects);
        if (cancelled) return;
        const { done, failed, found } = stepState(waitsFor, facts, progress, step.stage);
        if (found) remember(found);
        setSeen((prev) => (prev.step === step && prev.done === done && prev.failed === failed ? prev : { step, done, failed }));
      } catch (error) {
        console.warn('Could not look up the project for the guide', error); // looked up again below
      }
      if (!cancelled) timer = setTimeout(look, lookMs);
    };
    look();
    return () => { cancelled = true; clearTimeout(timer); };
  }, [step, waitsFor]);
  if (!waitsFor) return { done: true, failed: false };
  return seen.step === step ? seen : NOTHING;
}
