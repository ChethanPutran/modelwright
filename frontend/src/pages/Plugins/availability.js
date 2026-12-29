// What changed in the list of plugins that can be installed (GET /plugins/available).

/** Is any of them being installed now? */
export const installing = (plugins) => (plugins || []).some((p) => p.install_state === 'installing');

/** The installed plugins whose copy is being updated now. */
export const updating = (plugins) => (plugins || []).filter((p) => p.update?.state === 'installing');

/** Of the plugins that were being updated, those that are now up to date. */
export const justUpdated = (before, after) => {
  const was = new Set(updating(before).map((p) => p.id));
  return (after || []).filter((p) => was.has(p.id) && !p.update);
};

/** Of the plugins that were being updated, those whose update failed. */
export const justFailedUpdate = (before, after) => {
  const was = new Set(updating(before).map((p) => p.id));
  return (after || []).filter((p) => was.has(p.id) && p.update?.state === 'failed');
};

/** Of the plugins that were being installed, those whose installation failed. */
export const justFailedInstall = (before, after) => {
  const was = new Set((before || []).filter((p) => p.install_state === 'installing').map((p) => p.name));
  return (after || []).filter((p) => was.has(p.name) && p.install_state === 'failed');
};

/** The names of those that were not installed in `before` and are in `after`. */
export const justInstalled = (before, after) => {
  const had = new Set((before || []).filter((p) => p.installed).map((p) => p.name));
  return (after || []).filter((p) => p.installed && !had.has(p.name)).map((p) => p.name);
};

/** What the platform does with an installed plugin, in words. */
export const stateText = (plugin) => {
  if (!plugin.compatible) return 'Cannot be enabled: incompatible';
  if (plugin.status === 'failed') return 'Enabled, but it failed to load: see the error';
  return plugin.enabled ? 'Enabled' : 'Disabled';
};
