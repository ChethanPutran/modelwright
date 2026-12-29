// Opening a guided project from the Help menu or the tour, and creating it.
import { apiService } from '../../services/api.jsx';
import { getProjectId, isProjectChosen, openProject } from '../../services/project.js';
import { getTour } from '../tour/startTour.js';
import { stepHref } from './guideSteps.js';
import { readProgress, useGuideStore, writeProgress } from './guideStore.js';

/** Create the project of a guide; returns the progress at its first step. */
export async function startGuidedProject(guideId) {
  const started = await apiService.request('/sample-projects/guided/start', { method: 'POST', params: { guide_id: guideId } });
  const { project_id: projectId, graph_id: graphId, stages, materials } = started;
  return { guideId, projectId, graphId, stages, materials, objects: {}, index: 0, paused: false };
}

/** Let the user choose a guided project. */
export async function chooseGuide() {
  useGuideStore.getState().openChoice((await getTour()).guided_projects);
}

/** Continue the started guided project, in its own project; choose one when that project is gone. */
export async function continueGuide() {
  const { guided_projects: guides } = await getTour();
  const progress = readProgress();
  const guide = progress && guides.find((g) => g.id === progress.guideId);
  const exists = guide && (await apiService.listProjects()).some((p) => p.id === progress.projectId);
  if (!exists) {
    writeProgress(null);
    useGuideStore.getState().openChoice(guides);
  } else if (isProjectChosen() && progress.projectId === getProjectId()) {
    useGuideStore.getState().resume(guide, progress);
  } else {
    writeProgress({ ...progress, paused: false }); // continues after the reload that opening a project does
    openProject(progress.projectId, stepHref(guide.steps[progress.index] || guide.steps[0], progress));
  }
}
