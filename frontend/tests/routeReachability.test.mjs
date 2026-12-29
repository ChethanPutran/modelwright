// Every screen routed in App.jsx can be reached without typing its URL: it is a sidebar row or a page of the command
// palette (navigation/sections.js PAGES), or a documented link on another screen opens it.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const { OTHER_PAGES, PAGES, PROJECT_MENU, SECTIONS, WORKSPACE_SETTINGS } = await import('../src/navigation/sections.js');

const src = (file) => readFileSync(new URL(`../src/${file}`, import.meta.url), 'utf8');
// The routes of the app once a project is open (the second <Routes>), without the redirects.
const routes = [...src('App.jsx').matchAll(/<Route path="([^"]+)" element=\{<(?!Navigate)/g)].map((m) => m[1]).filter((p) => p !== '/' && p !== '*');

// Screens whose URL holds an id: the screen that links to them and the text of that link.
const LINKED = {
  '/studio/models/:graphId': ['pages/ModelStudio/index.jsx', '`/studio/models/${'],
  '/models/:modelName': ['pages/Models/index.jsx', '`/models/${encodeURIComponent(id)}`'],
  '/models/:modelName/versions/:version/export': ['pages/Models/index.jsx', '`${versionPath}/export`'],
  '/models/:modelName/versions/:version/card': ['pages/Models/index.jsx', '`${versionPath}/card`'],
  '/evaluation/:reportId': ['pages/Models/index.jsx', '`/evaluation/${'],
  '/deployments/:deploymentId': ['pages/Deployments/index.jsx', '`/deployments/${encodeURIComponent(id)}`'],
  '/deployments/:deploymentId/monitoring': ['pages/Deployments/index.jsx', '`${base}/monitoring`'],
  '/deployments/:deploymentId/rollouts': ['pages/Deployments/index.jsx', '`${base}/rollouts`'],
  // A rollout's own address; /rollouts shows the same screen on the newest rollout.
  '/deployments/:deploymentId/rollouts/:rolloutId': ['pages/Deployments/Rollout.jsx', 'rolloutId || list.data'],
  '/datasets/:datasetId': ['pages/Datasets/index.jsx', '`/datasets/${encodeURIComponent(id)}'],
  '/labeling/:taskId': ['pages/Labeling/TaskList.jsx', '`/labeling/${'],
  '/recipes/:recipeId': ['pages/Recipes/RecipeList.jsx', '`/recipes/${'],
  '/pipelines/:pipelineId': ['pages/Pipelines/index.jsx', '`/pipelines/${encodeURIComponent(id)}`'],
  '/pipelines/:pipelineId/overview': ['pages/Pipelines/index.jsx', '/overview`'],
  '/sweeps/:sweepId': ['pages/Sweeps/SweepList.jsx', '`/sweeps/${'],
  '/runs/:executionId/checkpoints': ['pages/Runs/FailedRun/index.jsx', '/checkpoints`'],
  '/runs/:executionId/failure': ['pages/Runs/RunsView/index.jsx', '/failure`'],
  '/data-pipelines/:id': ['pages/DataPipelines/index.jsx', '`/data-pipelines/${'],
  '/data-generators/:id': ['pages/DataGenerators/index.jsx', '`/data-generators/${'],
  '/compute/machines/:machineId': ['pages/Compute/MachinesTable.jsx', 'to={machinePath(m.id)}'],
};

// Pages without a sidebar row and the button or link that opens each one besides the palette.
const ENTRY_POINTS = {
  '/projects': ['components/ProjectSwitcher.jsx', "navigate('/projects')"],
  '/welcome': ['pages/Projects/index.jsx', "navigate('/welcome'"],
  '/new': ['pages/ModelStudio/index.jsx', "navigate('/new')"],
  // The studio's unsaved working copy (a template opened from the studio's own menu).
  '/studio/models/new': ['pages/ModelStudio/index.jsx', "'/studio/models/new'"],
  '/studio/import': ['pages/ModelStudio/index.jsx', "'/studio/import'"],
  '/federated': ['pages/Recipes/RecipeList.jsx', 'to="/federated"'],
  '/lineage': ['pages/Models/ModelCard.jsx', '`/lineage?uri='],
  '/compute': ['components/SidebarFooter.jsx', "navigate('/compute')"],
  '/settings': ['components/SidebarFooter.jsx', "navigate('/settings')"],
  // The admin screens list each other in their "Workspace settings" pane (opened from the footer's Compute line).
  '/team': ['components/WorkspaceSettingsPane.jsx', 'WORKSPACE_SETTINGS'],
  '/secrets': ['components/WorkspaceSettingsPane.jsx', 'WORKSPACE_SETTINGS'],
  '/plugins': ['components/WorkspaceSettingsPane.jsx', 'WORKSPACE_SETTINGS'],
  '/audit': ['components/WorkspaceSettingsPane.jsx', 'WORKSPACE_SETTINGS'],
  '/sdk': ['components/WorkspaceSettingsPane.jsx', 'WORKSPACE_SETTINGS'],
  // Bundles, Classroom and the welcome page are rows of the project menu.
  '/bundles': ['components/ProjectSwitcher.jsx', 'PROJECT_MENU'],
  '/classroom': ['components/ProjectSwitcher.jsx', 'PROJECT_MENU'],
};

test('App.jsx routes were found', () => {
  assert.ok(routes.length > 40, `only ${routes.length} routes parsed`);
  assert.ok(routes.includes('/welcome') && routes.includes('/new') && routes.includes('/federated'));
});

test('every route without an id is a sidebar row or a page of the command palette', () => {
  const pagePaths = new Set(PAGES.map((p) => p.path));
  const missing = routes.filter((r) => !r.includes(':') && !pagePaths.has(r));
  assert.deepEqual(missing, []);
});

test('the old address of the Access page opens Team', () => {
  assert.match(src('App.jsx'), /path="\/access" element=\{<Navigate to="\/team" replace \/>\}/);
});

test('every route with an id is opened by a documented link', () => {
  const undocumented = routes.filter((r) => r.includes(':') && !LINKED[r]);
  assert.deepEqual(undocumented, []);
  for (const [route, [file, snippet]] of Object.entries(LINKED)) {
    assert.ok(src(file).includes(snippet), `${route}: ${file} has no link "${snippet}"`);
  }
});

test('every page without a sidebar row has an entry point on screen besides the palette', () => {
  const sidebar = new Set(SECTIONS.flatMap((s) => s.items).map((i) => i.path));
  const offSidebar = [...new Set(OTHER_PAGES.map((p) => p.path))].filter((p) => !sidebar.has(p));
  assert.deepEqual(offSidebar.filter((p) => !ENTRY_POINTS[p]), []);
  for (const [path, [file, snippet]] of Object.entries(ENTRY_POINTS)) {
    assert.ok(src(file).includes(snippet), `${path}: ${file} has no link "${snippet}"`);
  }
  assert.deepEqual(PROJECT_MENU.map((p) => p.path), ['/bundles', '/classroom', '/welcome']);
  for (const path of ['/compute', '/team', '/secrets', '/plugins', '/audit', '/sdk']) {
    assert.ok(WORKSPACE_SETTINGS.some((p) => p.path === path), `${path} is not in the Workspace settings pane`);
  }
});
