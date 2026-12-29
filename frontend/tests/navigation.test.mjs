// The macOS-style sidebar: sections, item URLs and which row is active for a location.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { DASHBOARD_TABS, PAGES, SECTIONS, activeItemId, itemHref, pageTitle, tabFromSearch, visibleRows, withTab } = await import(
  '../src/navigation/sections.js'
);

test('sections are the rows of the Sidebar design and every page has a unique id', () => {
  assert.deepEqual(SECTIONS.map((s) => s.label), ['', 'Data', 'Build', 'Train', 'Ship']);
  assert.deepEqual(SECTIONS.map((s) => s.items.map((i) => i.label)), [
    ['Overview', 'Runs'],
    ['Datasets', 'Data Pipeline', 'Sources', 'Generators', 'Labeling'],
    ['Pipeline Canvas', 'Model Studio', 'Templates', 'Automations'],
    ['Recipes', 'Sweeps'],
    ['Models', 'Evaluation', 'Deployments', 'Batch Inference', 'Artifacts'],
  ]);
  const ids = PAGES.map((p) => p.id);
  assert.equal(new Set(ids).size, ids.length);
});

test('a row shows its children while it or one of them is open', () => {
  const rows = (section, active) => visibleRows(SECTIONS.find((s) => s.id === section), active).map((r) => (r.nested ? `> ${r.id}` : r.id));
  assert.deepEqual(rows('home', 'overview'), ['overview', 'runs']);
  assert.deepEqual(rows('home', 'runs'), ['overview', 'runs', '> compare', '> checkpoints']);
  assert.deepEqual(rows('home', 'checkpoints'), ['overview', 'runs', '> compare', '> checkpoints']);
  assert.deepEqual(rows('build', 'components'), ['builder', 'studio', '> components', 'templates', 'automations']);
  assert.deepEqual(rows('ship', 'monitoring').slice(2, 4), ['deployments', '> monitoring']);
  // Every child is still a page the command palette lists and the tour can open.
  for (const child of SECTIONS.flatMap((s) => s.items.flatMap((i) => i.children || []))) assert.ok(PAGES.some((p) => p.id === child.id));
});

test('every dashboard tab is a page that opens it by URL', () => {
  const tabs = PAGES.filter((i) => i.tab).map((i) => i.tab);
  assert.deepEqual([...tabs].sort(), [...DASHBOARD_TABS].sort());
  const runs = SECTIONS.flatMap((s) => s.items).find((i) => i.id === 'runs');
  assert.equal(itemHref(runs), '/dashboard?tab=runs');
  assert.equal(tabFromSearch('?tab=runs'), 1);
  assert.equal(tabFromSearch('?tab=nope'), -1);
  assert.equal(tabFromSearch(''), -1);
  assert.equal(tabFromSearch(new URLSearchParams('tab=logs')), 4);
});

test('the active row comes from the path, the tab in the URL, or the stored tab', () => {
  assert.equal(activeItemId('/datasets', ''), 'datasets');
  assert.equal(activeItemId('/overview', ''), 'overview');
  assert.equal(activeItemId('/studio/models/g1', ''), 'studio');
  assert.equal(activeItemId('/dashboard', '?tab=artifacts'), 'artifacts');
  assert.equal(activeItemId('/dashboard', '', 2), 'runs');
  assert.equal(activeItemId('/dashboard', '?tab=logs'), 'runs');
  assert.equal(activeItemId('/lineage', ''), 'models');
  assert.equal(activeItemId('/federated', ''), 'recipes');
  assert.equal(activeItemId('/settings', ''), null);
  assert.equal(activeItemId('/compute', ''), null);
  assert.equal(activeItemId('/unknown', ''), null);
});

test('the toolbar title names the screen', () => {
  assert.equal(pageTitle('/dashboard', '?tab=runs'), 'Runs');
  assert.equal(pageTitle('/projects', ''), 'Projects');
  assert.equal(pageTitle('/dashboard', '?tab=history'), 'History');
  assert.equal(pageTitle('/compute', ''), 'Compute');
  assert.equal(pageTitle('/elsewhere', ''), 'Modelwright');
});

test('setting the tab keeps the other query parameters', () => {
  assert.equal(withTab('?run=r1', 1).toString(), 'run=r1&tab=runs');
  assert.equal(withTab('?tab=logs', 5).get('tab'), 'artifacts');
  assert.equal(withTab('', 99).get('tab'), 'builder');
});

test('pages over Model Studio and the first-run pages have their titles and rows', () => {
  assert.equal(pageTitle('/new', ''), 'New model');
  assert.equal(pageTitle('/studio/import', '?graph=g1'), 'Import model');
  assert.equal(activeItemId('/new', ''), 'studio');
  assert.equal(activeItemId('/studio/import', ''), 'studio');
  assert.equal(pageTitle('/welcome', ''), 'Welcome');
  assert.equal(activeItemId('/projects', ''), null);
  assert.equal(activeItemId('/welcome', ''), null);
});

test('detail screens have their own title and the designs\' active row', () => {
  assert.equal(pageTitle('/runs/abc/checkpoints', ''), 'Checkpoints');
  assert.equal(pageTitle('/runs/abc/failure', '?step=train'), 'Failed run');
  assert.equal(activeItemId('/runs/abc/checkpoints', ''), 'checkpoints');
  assert.equal(activeItemId('/runs/abc/failure', ''), 'runs');
  assert.equal(activeItemId('/deployments/latest/monitoring', ''), 'monitoring');
  assert.equal(activeItemId('/deployments', ''), 'deployments');
  assert.equal(activeItemId('/recipes/rc_1', ''), 'recipes');
});

test('detail screens link back to the list they were opened from', async () => {
  const { backLink } = await import('../src/navigation/sections.js');
  assert.deepEqual(backLink('/recipes/r1'), { to: '/recipes', label: 'Recipes' });
  assert.deepEqual(backLink('/pipelines/p1'), { to: '/pipelines', label: 'Pipelines' });
  assert.deepEqual(backLink('/pipelines/p1/overview'), { to: '/pipelines/p1', label: 'Canvas' });
  assert.deepEqual(backLink('/studio/models/g1'), { to: '/studio/models', label: 'Models' });
  assert.deepEqual(backLink('/models/m/versions/2/card'), { to: '/models/m', label: 'Model' });
  assert.deepEqual(backLink('/deployments/d/rollouts/r'), { to: '/deployments/d', label: 'Deployment' });
  assert.equal(backLink('/recipes'), null);
  assert.equal(backLink('/studio/models'), null);
});

test('Compute and Settings are offered to platform admins only', async () => {
  const { HOME_PLATFORM, PAGES, WORKSPACE_SETTINGS, WORKSPACE_SETTINGS_MORE, forRole } = await import('../src/navigation/sections.js');
  const ids = (items) => items.map((i) => i.id);
  for (const items of [PAGES, HOME_PLATFORM, WORKSPACE_SETTINGS, WORKSPACE_SETTINGS_MORE]) {
    assert.deepEqual(forRole(items, true), items);
    assert.ok(!ids(forRole(items, false)).some((id) => id === 'compute' || id === 'settings'));
  }
  assert.ok(ids(forRole(PAGES, false)).includes('team') && ids(forRole(HOME_PLATFORM, false)).includes('access'));
});
