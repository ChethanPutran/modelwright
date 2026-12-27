// Opening the guided project from the Help menu or the tour, and creating it.
import { apiService } from '../../services/api.jsx';
import { getProjectId, isProjectChosen, openProject } from '../../services/project.js';
import { getTour } from '../tour/startTour.js';
import { stepHref } from './guideSteps.js';
import { readProgress, useGuideStore, writeProgress } from './guideStore.js';

/** Create the project; returns the progress at its first step. */
export async function startGuidedProject() {
  const { project_id: projectId, graph_id: graphId, stages } = await apiService.request('/sample-projects/guided/start', { method: 'POST' });
  return { projectId, graphId, stages, index: 0, paused: false };
}

/** Continue the started guided project, in its own project, or tell the story of a new one. */
export async function openGuide() {
  const { guided_project: guide } = await getTour();
  const progress = readProgress();
  const exists = progress && (await apiService.listProjects()).some((p) => p.id === progress.projectId);
  if (!exists) {
    writeProgress(null);
    useGuideStore.getState().openStory(guide);
  } else if (isProjectChosen() && progress.projectId === getProjectId()) {
    useGuideStore.getState().resume(guide, progress);
  } else {
    writeProgress({ ...progress, paused: false }); // continues after the reload that opening a project does
    openProject(progress.projectId, stepHref(guide.steps[progress.index] || guide.steps[0], progress));
  }
}
