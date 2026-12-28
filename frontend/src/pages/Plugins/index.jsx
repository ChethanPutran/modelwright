// Plugins (d21 "Plugins"): installed plugin packages, what they provide, compatibility, their load state and errors,
// packages that could not be read, and enable / disable. Plugins that ship with the platform
// are installed here with a button; other packages by the operator, then registered here.
// Kinds (the filter tabs) and the platform plugin API version come from GET /plugins.
import { useCallback, useState } from 'react';
import { Alert, Box, Button, LinearProgress, TextField, Typography } from '@mui/material';
import { Callout, PageHeading, compactInputSx, designPageSx, useConfirm } from '../../components/ui';
import WorkspaceSettingsPane from '../../components/WorkspaceSettingsPane';
import SegmentedControl from '../../components/ui/SegmentedControl';
import { useApiData } from '../../hooks/useApiData';
import { loadStageDefinitions } from '../../constants/pipelineStages';
import { runAction } from '../../utils/plannedAction';
import { getPlugins, installPlugin, updatePlugin } from './api';
import PluginCard from './PluginCard';
import AvailablePlugins from './AvailablePlugins';

export default function Plugins() {
  const { data: catalog, error, loading, reload } = useApiData(getPlugins);
  const [kind, setKind] = useState('all');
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
      const ok = await confirm({ title: `Enable ${plugin.name}?`, message: `It asks for:\n${list}`, confirmLabel: 'Approve and Enable' });
      if (!ok) return;
      body.approve_permissions = pending.map((p) => p.id);
    }
    act(() => updatePlugin(plugin.id, body), `${plugin.name} ${enabled ? 'enabled' : 'disabled'}.`);
  };

  if (loading) return <><WorkspaceSettingsPane active="plugins" /><LinearProgress /></>;
  if (error) return <><WorkspaceSettingsPane active="plugins" /><Alert severity="error">Could not load plugins: {error}</Alert></>;

  // Only the kinds installed plugins have: the platform knows many more than fit in a row.
  const kinds = catalog.kinds.filter((k) => catalog.items.some((p) => p.kinds.includes(k.id)));
  const shown = kind === 'all' ? catalog.items : catalog.items.filter((p) => p.kinds.includes(kind));

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '12px', minWidth: 0, ...designPageSx(14, 18) }}>
      <WorkspaceSettingsPane active="plugins" />
      {confirmDialog}
      <PageHeading title="Plugins" subtitle={`Platform plugin API ${catalog.plugin_api_version} · ${catalog.items.length} installed`}>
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

      <SegmentedControl
        variant="pill" ariaLabel="Plugin kind" value={kind} onChange={setKind} sx={{ alignSelf: 'flex-start', flexWrap: 'wrap', maxWidth: '100%' }}
        options={[{ id: 'all', label: 'All' }, ...kinds]}
      />

      {(catalog.unreadable || []).length > 0 && (
        <Alert severity="warning">
          <Typography variant="body2" sx={{ fontWeight: 600 }}>Plugin packages that could not be read</Typography>
          {catalog.unreadable.map((u) => (
            <Typography key={`${u.ref}:${u.name}`} variant="body2">{u.ref}: {u.error}</Typography>
          ))}
        </Alert>
      )}

      <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
        {shown.length === 0 && (
          <Typography variant="body2" color="text.secondary">
            {catalog.items.length ? 'No plugin of this kind.' : 'No plugins installed yet. Install one below.'}
          </Typography>
        )}
        {shown.map((p) => <PluginCard key={p.id} plugin={p} onToggle={toggle} />)}
      </Box>

      <AvailablePlugins onInstalled={pluginsChanged} />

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
