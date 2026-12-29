// Plugins (d21 "Plugins"): installed plugin packages, what they provide, compatibility, their load state and errors,
// packages that could not be read, and enable / disable; beside them the ones to install. Plugins that ship with the platform
// are installed here with a button; other packages by the operator, then registered here.
// Kinds (the filter tabs) and the platform plugin API version come from GET /plugins.
import { useCallback, useState } from 'react';
import { Alert, Box, Button, LinearProgress, TextField, Typography } from '@mui/material';
import { Callout, PageHeading, compactInputSx, designPageSx, useConfirm } from '../../components/ui';
import WorkspaceSettingsPane from '../../components/WorkspaceSettingsPane';
import { useApiData } from '../../hooks/useApiData';
import { loadStageDefinitions } from '../../constants/pipelineStages';
import { runAction } from '../../utils/plannedAction';
import { getPlugins, installPlugin, uninstallPlugin, updatePlugin } from './api';
import AvailablePlugins from './AvailablePlugins';
import InstalledPlugins from './InstalledPlugins';

export default function Plugins() {
  const { data: catalog, error, loading, reload } = useApiData(getPlugins);
  const [source, setSource] = useState('');
  const [message, setMessage] = useState(null);
  const [confirm, confirmDialog] = useConfirm();

  // The builder's stages are loaded once, when the app starts; a plugin that comes or goes changes them.
  const pluginsChanged = useCallback(() => {
    reload();
    loadStageDefinitions({ force: true }).catch((err) => setMessage({
      severity: 'warning', text: `Refresh the page to see the new stages in the builder (${err.message}).`,
    }));
  }, [reload]);

  const act = async (action, doneText) => {
    const result = await runAction(action, doneText);
    setMessage(result);
    if (result.severity === 'success') pluginsChanged();
    return result.severity === 'success';
  };

  const register = async () => {
    if (await act(() => installPlugin(source.trim()), `Found ${source.trim()}.`)) setSource('');
  };

  const toggle = async (plugin, enabled) => {
    const pending = plugin.permissions.filter((p) => !p.approved);
    const body = { enabled };
    if (enabled && pending.length) {
      const list = pending.map((p) => `• ${p.id}: ${p.detail}`).join('\n');
      const ok = await confirm({ title: `Enable ${plugin.label}?`, message: `It asks for:\n${list}`, confirmLabel: 'Approve and Enable' });
      if (!ok) return;
      body.approve_permissions = pending.map((p) => p.id);
    }
    act(() => updatePlugin(plugin.id, body), `${plugin.label} ${enabled ? 'enabled' : 'disabled'}.`);
  };

  const uninstall = async (plugin) => {
    const ok = await confirm({
      title: `Uninstall ${plugin.label}?`,
      message: 'What it adds disappears for every project, and pipelines that use it fail until it is installed again. What it already made is kept.',
      confirmLabel: 'Uninstall', destructive: true,
    });
    if (ok) act(() => uninstallPlugin(plugin.id), `${plugin.label} uninstalled.`);
  };

  if (loading && !catalog) return <><WorkspaceSettingsPane active="plugins" /><LinearProgress /></>;
  if (error) return <><WorkspaceSettingsPane active="plugins" /><Alert severity="error">Could not load plugins: {error}</Alert></>;

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '12px', minWidth: 0, ...designPageSx(14, 18) }}>
      <WorkspaceSettingsPane active="plugins" />
      {confirmDialog}
      <PageHeading title="Plugins" subtitle={`Platform plugin API ${catalog.plugin_api_version}`}>
        <TextField
          size="small" placeholder="Installed package or plugin name" value={source} sx={{ width: 240, ...compactInputSx }}
          slotProps={{ htmlInput: { 'aria-label': 'Installed package or plugin name' } }}
          onChange={(e) => setSource(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter' && source.trim()) register(); }}
        />
        <Button variant="contained" title="Look for newly installed plugin packages and show the one named"
                onClick={() => (source.trim() ? register() : null)}>Find installed plugin</Button>
      </PageHeading>

      {message && <Alert severity={message.severity} onClose={() => setMessage(null)}>{message.text}</Alert>}

      {(catalog.unreadable || []).length > 0 && (
        <Alert severity="warning">
          <Typography variant="body2" sx={{ fontWeight: 600 }}>Plugin packages that could not be read</Typography>
          {catalog.unreadable.map((u) => (
            <Typography key={`${u.ref}:${u.name}`} variant="body2">{u.ref}: {u.error}</Typography>
          ))}
        </Alert>
      )}

      <Box sx={{ display: 'grid', gridTemplateColumns: { xs: 'minmax(0, 1fr)', lg: 'repeat(2, minmax(0, 1fr))' }, gap: '12px', alignItems: 'start' }}>
        <InstalledPlugins catalog={catalog} onToggle={toggle} onUninstall={uninstall} />
        <AvailablePlugins onInstalled={pluginsChanged} installedCount={catalog.items.length} />
      </Box>

      <Callout tone="info" sx={{ lineHeight: 1.45 }}>
        Plugin code runs inside the platform's own processes, with the platform's access, so install only packages you
        trust. The ones under Available to install ship with the platform; an operator adds any other on the server (or to
        the image), then finds it here by name. A plugin that asks for
        permissions starts disabled until an owner approves them. What an enabled plugin provides appears where it
        belongs, such as the builder's stages, the component palette or the data-pipeline steps.
      </Callout>
    </Box>
  );
}
