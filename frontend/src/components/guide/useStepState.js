// Follows whether the guided step on screen is done, by looking at the canvas (kept in this browser) and, for the steps
// about the run, at the project's runs.
import { useEffect, useState } from 'react';
import { apiService } from '../../services/api.jsx';
import { readPersistentState } from '../../hooks/usePersistentState.js';
import { stepState } from './guideSteps.js';

const LOOK_MS = 1000;
const RUNS_LOOK_MS = 3000;
const RECENT_RUNS = 5;

export const canvasPipeline = () => readPersistentState('builder.pipeline', [], Array.isArray);

export function useStepState(step) {
  const waitsFor = step.done_when;
  const [seen, setSeen] = useState({ step: null, done: false, failed: false });
  useEffect(() => {
    if (!waitsFor) return undefined;
    const aboutRuns = waitsFor.startsWith('run_');
    let cancelled = false;
    let timer = 0;
    const look = async () => {
      try {
        const runs = aboutRuns ? (await apiService.listExecutions(RECENT_RUNS))?.executions || [] : [];
        if (cancelled) return;
        const { done, failed } = stepState(waitsFor, { pipeline: canvasPipeline(), runs });
        setSeen((prev) => (prev.step === step && prev.done === done && prev.failed === failed ? prev : { step, done, failed }));
      } catch (error) {
        console.warn('Could not look up the runs for the guide', error); // looked up again below
      }
      if (!cancelled) timer = setTimeout(look, aboutRuns ? RUNS_LOOK_MS : LOOK_MS);
    };
    look();
    return () => { cancelled = true; clearTimeout(timer); };
  }, [step, waitsFor]);
  if (!waitsFor) return { done: true, failed: false };
  return seen.step === step ? seen : { done: false, failed: false };
}
