// The sidebar's sections (Overview and Runs, Data, Build, Train, Ship), as the Sidebar design draws them plus Data ›
// Generators (D25); Runs sits at the top because it lists every kind of run (data, training, evaluation, release,
// deployment), not only training. A dashboard tab is addressed as /dashboard?tab=<key>. Screens without a sidebar row
// (OTHER_SCREENS) name the row they belong to,
// as the designs highlight it. `children` are pages that belong to a row: the sidebar shows them under it while the row
// or one of them is open. The product tour names sections and rows by `id`. Pure data and functions, so it can be tested without React.

export const DASHBOARD_TABS = ['builder', 'runs', 'history', 'jobs', 'logs', 'artifacts'];

export const SECTIONS = [
  {
    id: 'home',
    label: '',
    items: [
      { id: 'overview', label: 'Overview', icon: 'overview', path: '/overview' },
      { id: 'runs', label: 'Runs', icon: 'runs', path: '/dashboard', tab: 'runs', children: [
        { id: 'compare', label: 'Compare', icon: 'compare', path: '/compare' },
        { id: 'checkpoints', label: 'Checkpoints', icon: 'checkpoints', path: '/checkpoints' },
      ] },
    ],
  },
  {
    id: 'data',
    label: 'Data',
    items: [
      { id: 'datasets', label: 'Datasets', icon: 'datasets', path: '/datasets' },
      { id: 'data-pipelines', label: 'Data Pipeline', icon: 'datapipe', path: '/data-pipelines' },
      { id: 'data-sources', label: 'Sources', icon: 'sources', path: '/data-sources' },
      { id: 'data-generators', label: 'Generators', icon: 'generators', path: '/data-generators' },
      { id: 'labeling', label: 'Labeling', icon: 'labeling', path: '/labeling' },
    ],
  },
  {
    id: 'build',
    label: 'Build',
    items: [
      { id: 'builder', label: 'Pipeline Canvas', icon: 'canvas', path: '/pipelines' },
      { id: 'studio', label: 'Model Studio', icon: 'studio', path: '/studio/models', children: [
        { id: 'components', label: 'Components', icon: 'components', path: '/studio/components' },
      ] },
      { id: 'templates', label: 'Templates', icon: 'templates', path: '/templates' },
      { id: 'automations', label: 'Automations', icon: 'automations', path: '/automations' },
    ],
  },
  {
    id: 'train',
    label: 'Train',
    items: [
      { id: 'recipes', label: 'Recipes', icon: 'recipes', path: '/recipes' },
      { id: 'sweeps', label: 'Sweeps', icon: 'sweeps', path: '/sweeps' },
    ],
  },
  {
    id: 'ship',
    label: 'Ship',
    items: [
      { id: 'models', label: 'Models', icon: 'models', path: '/models' },
      { id: 'evaluation', label: 'Evaluation', icon: 'evaluation', path: '/evaluation' },
      { id: 'deployments', label: 'Deployments', icon: 'deployments', path: '/deployments', children: [
        { id: 'monitoring', label: 'Monitoring', icon: 'monitoring', path: '/deployments/latest/monitoring' },
      ] },
      { id: 'batch', label: 'Batch Inference', icon: 'batch', path: '/batch-inference' },
      { id: 'artifacts', label: 'Artifacts', icon: 'artifacts', path: '/dashboard', tab: 'artifacts' },
    ],
  },
];

// Pages without a sidebar row: reached from another screen, the footer (Compute, Settings), the project menu or the
// command palette. `item` is the sidebar row the designs highlight on that page (null: none).
export const OTHER_PAGES = [
  { id: 'projects', label: 'Projects', path: '/projects', item: null },
  { id: 'welcome', label: 'Welcome', path: '/welcome', item: null },
  // The new-model wizard and the import sheet open over Model Studio.
  { id: 'new-model', label: 'New model', path: '/new', item: 'studio' },
  { id: 'unsaved-model', label: 'Unsaved model', path: '/studio/models/new', item: 'studio' },
  { id: 'import-model', label: 'Import model', path: '/studio/import', item: 'studio' },
  { id: 'history', label: 'History', path: '/dashboard', tab: 'history', item: 'runs' },
  { id: 'jobs', label: 'Active Jobs', path: '/dashboard', tab: 'jobs', item: 'runs' },
  { id: 'logs', label: 'Logs', path: '/dashboard', tab: 'logs', item: 'runs' },
  // The pipelines list is the Pipeline Canvas row; the builder's own (unsaved) canvas is a tab of the dashboard.
  { id: 'scratch-canvas', label: 'Pipeline Canvas', path: '/dashboard', tab: 'builder', item: 'builder' },
  { id: 'lineage', label: 'Lineage', path: '/lineage', item: 'models' },
  { id: 'federated', label: 'Federated', path: '/federated', item: 'recipes' },
  { id: 'bundles', label: 'Bundles', path: '/bundles', item: 'overview' },
  { id: 'classroom', label: 'Classroom', path: '/classroom', item: 'overview' },
  { id: 'compute', label: 'Compute', path: '/compute', item: null, admin: true },
  { id: 'team', label: 'Team', path: '/team', item: null },
  { id: 'secrets', label: 'Secrets', path: '/secrets', item: null },
  { id: 'plugins', label: 'Plugins', path: '/plugins', item: null },
  { id: 'audit', label: 'Audit log', path: '/audit', item: null },
  { id: 'sdk', label: 'API & SDK', path: '/sdk', item: null },
  { id: 'access', label: 'Access', path: '/access', item: null },
  { id: 'settings', label: 'Settings', path: '/settings', item: null, admin: true },
];

// The project menu's rows below the projects (the sidebar's project button): pages about the open project as a whole.
export const PROJECT_MENU = [
  { id: 'bundles', label: 'Export or import a bundle…', path: '/bundles' },
  { id: 'classroom', label: 'Classroom', path: '/classroom' },
  { id: 'welcome', label: 'Getting started', path: '/welcome' },
];

// The "Platform" rows of the projects home sidebar (the Main design), under its list of projects.
export const HOME_PLATFORM = [
  { id: 'datasets', label: 'Datasets', icon: 'listLines', path: '/datasets' },
  { id: 'studio', label: 'Model Studio', icon: 'graphNodes', path: '/studio/models' },
  { id: 'access', label: 'Access', icon: 'settingsAccess', path: '/access' },
  { id: 'settings', label: 'Settings', icon: 'gear', path: '/settings', admin: true },
];

// Compute and Settings are for platform admins (the server refuses everyone else), so `admin: true` rows are left out
// of what other people are offered: the sidebar footer, the Platform rows, the settings pane and the command palette.

/** The rows a person sees: every row for a platform admin, else the rows not marked `admin`. */
export const forRole = (items, isAdmin) => (isAdmin ? items : items.filter((item) => !item.admin));

/** A section's rows as the sidebar shows them: a row's children follow it while the row or one of them is active. */
export const visibleRows = (section, activeId) => section.items.flatMap((item) => {
  const children = item.children || [];
  const open = item.id === activeId || children.some((c) => c.id === activeId);
  return [item, ...(open ? children.map((c) => ({ ...c, nested: true })) : [])];
});

/** Every page the app links to by name: the sidebar rows with their children, then the other pages (the command palette lists them). */
export const PAGES = [...SECTIONS.flatMap((s) => s.items.flatMap((i) => [i, ...(i.children || [])])), ...OTHER_PAGES];

/** The URL a sidebar item opens. */
export const itemHref = (item) => (item.tab ? `${item.path}?tab=${item.tab}` : item.path);

/** The dashboard tab index named by a query string or URLSearchParams, or -1 when it names none. */
export const tabFromSearch = (search) => DASHBOARD_TABS.indexOf(new URLSearchParams(search || '').get('tab') || '');

/** A copy of `params` (URLSearchParams or a query string) with the dashboard tab set to `index`. */
export function withTab(params, index) {
  const next = new URLSearchParams(params);
  next.set('tab', DASHBOARD_TABS[index] || DASHBOARD_TABS[0]);
  return next;
}

/**
 * The id of the sidebar item for a location. On /dashboard without a tab in the URL, `storedTab` (the tab the
 * dashboard last showed) decides.
 */
export function activeItemId(pathname, search, storedTab = 0) {
  const detail = detailScreen(pathname);
  if (detail) return detail.item;
  const page = pageFor(pathname, search, storedTab);
  if (!page) return null;
  return 'item' in page ? page.item : page.id;
}

// The page (sidebar row or other page) for a location; dashboard tabs are told apart by ?tab=, else `storedTab`.
function pageFor(pathname, search, storedTab) {
  if (pathname === '/dashboard' || pathname.startsWith('/dashboard/')) {
    const index = tabFromSearch(search);
    const tab = DASHBOARD_TABS[index >= 0 ? index : storedTab] || 'builder';
    return PAGES.find((p) => p.tab === tab);
  }
  return PAGES.find((p) => !p.tab && (pathname === p.path || pathname.startsWith(`${p.path}/`)));
}

// Screens reached from another screen rather than the sidebar: their toolbar title and the sidebar row they belong to.
const DETAIL_SCREENS = [
  { pattern: /^\/checkpoints\/?$/, title: 'Checkpoints', item: 'checkpoints' },
  { pattern: /^\/runs\/[^/]+\/checkpoints\/?$/, title: 'Checkpoints', item: 'checkpoints' },
  { pattern: /^\/deployments\/[^/]+\/monitoring\/?$/, title: 'Monitoring', item: 'monitoring' },
  { pattern: /^\/runs\/[^/]+\/failure\/?$/, title: 'Failed run', item: 'runs' },
];

const detailScreen = (pathname) => DETAIL_SCREENS.find((d) => d.pattern.test(pathname));

// The list a detail screen was opened from, for its "back" link in the toolbar (a screen's own <PageHeading back> wins).
// Each entry: the address pattern (captures are ids, kept as in the URL) and the list's address and name.
const BACK_LINKS = [
  { pattern: /^\/models\/([^/]+)\/versions\/[^/]+\/(?:export|card)\/?$/, to: (m) => `/models/${m[1]}`, label: 'Model' },
  { pattern: /^\/models\/[^/]+\/?$/, to: () => '/models', label: 'Models' },
  { pattern: /^\/evaluation\/[^/]+\/?$/, to: () => '/evaluation', label: 'Evaluation' },
  { pattern: /^\/deployments\/([^/]+)\/(?:monitoring|rollouts(?:\/[^/]+)?)\/?$/, to: (m) => `/deployments/${m[1]}`, label: 'Deployment' },
  { pattern: /^\/deployments\/[^/]+\/?$/, to: () => '/deployments', label: 'Deployments' },
  { pattern: /^\/datasets\/[^/]+\/?$/, to: () => '/datasets', label: 'Datasets' },
  { pattern: /^\/labeling\/[^/]+\/?$/, to: () => '/labeling', label: 'Labeling' },
  { pattern: /^\/recipes\/[^/]+\/?$/, to: () => '/recipes', label: 'Recipes' },
  { pattern: /^\/pipelines\/([^/]+)\/overview\/?$/, to: (m) => `/pipelines/${m[1]}`, label: 'Canvas' },
  { pattern: /^\/pipelines\/[^/]+\/?$/, to: () => '/pipelines', label: 'Pipelines' },
  { pattern: /^\/sweeps\/[^/]+\/?$/, to: () => '/sweeps', label: 'Sweeps' },
  { pattern: /^\/studio\/models\/[^/]+\/?$/, to: () => '/studio/models', label: 'Models' },
  { pattern: /^\/data-pipelines\/[^/]+\/?$/, to: () => '/data-pipelines', label: 'Data pipelines' },
  { pattern: /^\/data-generators\/[^/]+\/?$/, to: () => '/data-generators', label: 'Generators' },
  { pattern: /^\/runs\/[^/]+\/checkpoints\/?$/, to: () => '/checkpoints', label: 'Checkpoints' },
  { pattern: /^\/runs\/[^/]+\/failure\/?$/, to: () => '/dashboard?tab=runs', label: 'Runs' },
];

/** The "back" link of a detail screen ({ to, label }), or null on a list or top-level screen. */
export function backLink(pathname) {
  for (const b of BACK_LINKS) {
    const m = pathname.match(b.pattern);
    if (m) return { to: b.to(m), label: b.label };
  }
  return null;
}

/** The toolbar title for a location: the active item's label, else the app name. */
export function pageTitle(pathname, search, storedTab = 0) {
  const detail = detailScreen(pathname);
  if (detail) return detail.title;
  return pageFor(pathname, search, storedTab)?.label || 'Modelwright';
}

// The "Workspace settings" list pane of the admin screens (Compute, Team, Secrets, Plugins, Audit log, API and SDK).
export const WORKSPACE_SETTINGS = [
  { id: 'compute', label: 'Compute', path: '/compute', admin: true },
  { id: 'team', label: 'Team', path: '/team' },
  { id: 'secrets', label: 'Secrets', path: '/secrets' },
  { id: 'plugins', label: 'Plugins', path: '/plugins' },
  { id: 'audit', label: 'Audit log', path: '/audit' },
  { id: 'sdk', label: 'API and SDK', path: '/sdk' },
];
export const WORKSPACE_SETTINGS_MORE = [{ id: 'settings', label: 'Preferences…', path: '/settings', admin: true }];
