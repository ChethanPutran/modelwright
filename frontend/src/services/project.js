// The project the UI works in (ISS-0045, ISS-0057). Sent as X-Project-Id on every API call; kept in this browser.
// Everything the UI keeps in the browser (builder pipeline, saved pipelines, Model Studio draft) is kept per project.
import { objectPath } from '../navigation/objectRoutes.js';

const KEY = 'modelwright.project';
const CHOSEN_KEY = 'modelwright.projectChosen';
export const DEFAULT_PROJECT = 'default';

export const getProjectId = () => {
  try {
    return window.localStorage.getItem(KEY) || DEFAULT_PROJECT;
  } catch {
    return DEFAULT_PROJECT;
  }
};

// Whether this browser has opened a project yet: until then the app shows the projects page first.
export const isProjectChosen = () => {
  try {
    return window.localStorage.getItem(CHOSEN_KEY) === '1';
  } catch {
    return true; // storage disabled: do not trap the user on the projects page
  }
};

export const setProjectId = (projectId) => {
  try {
    if (projectId && projectId !== DEFAULT_PROJECT) window.localStorage.setItem(KEY, projectId);
    else window.localStorage.removeItem(KEY);
    window.localStorage.setItem(CHOSEN_KEY, '1');
  } catch {
    /* storage disabled: the choice lasts until the page closes */
  }
};

// A link may name its project (?project=<id>), as Doc Explainer's "Open in Studio" does (ISS-0680). Graphs, runs and datasets
// belong to a project, so a link opened in whatever project this browser had open showed "not found". The link's project
// becomes this browser's choice before the app starts, and the parameter leaves the address so a reload does not repeat it.
export const PROJECT_PARAM = 'project';

export const linkedProject = (search) => {
  const projectId = new URLSearchParams(search).get(PROJECT_PARAM)?.trim();
  return projectId || null;
};

export const followProjectLink = (location = window.location, history = window.history) => {
  const projectId = linkedProject(location.search);
  if (!projectId) return false;
  setProjectId(projectId);
  const params = new URLSearchParams(location.search);
  params.delete(PROJECT_PARAM);
  const rest = params.toString();
  history.replaceState(history.state, '', `${location.pathname}${rest ? `?${rest}` : ''}${location.hash}`);
  return true;
};

// A project was created, renamed or deleted on this page: lists of projects elsewhere on it (the projects home's
// sidebar) load again.
const PROJECTS_CHANGED_EVENT = 'modelwright.projectsChanged';
export const notifyProjectsChanged = () => window.dispatchEvent(new Event(PROJECTS_CHANGED_EVENT));
export const onProjectsChanged = (listener) => {
  window.addEventListener(PROJECTS_CHANGED_EVENT, listener);
  return () => window.removeEventListener(PROJECTS_CHANGED_EVENT, listener);
};

// Opening a project reloads the app, so every page and connection starts over in it.
export const openProject = (projectId, path = '/overview') => {
  setProjectId(projectId);
  window.location.assign(path);
};

// The New Project sheet with a pipeline template of the Templates gallery chosen.
export const newProjectPath = (pipelineTemplateId) => `/projects?new=1&pipeline_template=${encodeURIComponent(pipelineTemplateId)}`;

// Where a project just created opens: on the pipeline its template made, else where the starting point says.
export const newProjectStart = (project, template) =>
  (project.pipeline_id ? objectPath({ kind: 'pipeline', id: project.pipeline_id }) : template?.path);

// A browser-storage key within the current project. The default project keeps the unprefixed keys, so what was
// stored before projects existed stays in Default.
export const projectStorageKey = (key, projectId = getProjectId()) =>
  projectId === DEFAULT_PROJECT ? key : `p.${projectId}.${key}`;

// The shared default project, by id or flag; it is listed as "Default (shared)", after the named projects.
export const isDefaultProject = (project) => project.id === DEFAULT_PROJECT || Boolean(project.is_default);
export const projectLabel = (project) => (isDefaultProject(project) ? `${project.name} (shared)` : project.name);

// Projects as the projects home lists them: the most recently changed first, the shared default last.
export const orderProjects = (projects) => (projects || []).slice().sort((a, b) => {
  if (isDefaultProject(a) !== isDefaultProject(b)) return isDefaultProject(a) ? 1 : -1;
  const at = a.stats?.modified_at || a.created_at || '';
  const bt = b.stats?.modified_at || b.created_at || '';
  return String(bt).localeCompare(String(at));
});
