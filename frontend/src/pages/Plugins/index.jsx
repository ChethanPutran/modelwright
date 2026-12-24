// Plugins (d21 "Plugins"): installed plugin packages, what they provide, compatibility, their load state and errors,
// packages that could not be read, and enable / disable. Packages are installed by the operator, then registered here.
// Kinds (the filter tabs) and the platform plugin API version come from GET /plugins.
import { useState } from 'react';
import { Alert, Box, Button, LinearProgress, TextField, Typography } from '@mui/material';
import { Callout, PageHeading, compactInputSx, designPageSx, useConfirm } from '../../components/ui';
import WorkspaceSettingsPane from '../../components/WorkspaceSettingsPane';
import SegmentedControl from '../../components/ui/SegmentedControl';
import { useApiData } from '../../hooks/useApiData';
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

  const act = async (action, doneText) => {
    const result = await runAction(action, doneText);
    setMessage(result);
    if (result.severity === 'success') reload();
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
        variant="pill" ariaLabel="Plugin kind" value={kind} onChange={setKind} sx={{ alignSelf: 'flex-start' }}
        options={[{ id: 'all', label: 'All' }, ...catalog.kinds]}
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
            {catalog.items.length ? 'No plugin of this kind.' : 'No plugins installed. Install a plugin package on the server, then find it here by name.'}
          </Typography>
        )}
        {shown.map((p) => <PluginCard key={p.id} plugin={p} onToggle={toggle} />)}
      </Box>

      <AvailablePlugins />

      <Callout tone="info" sx={{ lineHeight: 1.45 }}>
        Plugin code runs inside the platform's own processes, with the platform's access, so install only packages you
        trust: an operator adds them on the server (or to the image), then they appear here. A plugin that asks for
        permissions starts disabled until an owner approves them. What an enabled plugin provides appears where it
        belongs (the component palette, the deployment targets, the data-pipeline steps and frameworks).
      </Callout>
    </Box>
  );
}
