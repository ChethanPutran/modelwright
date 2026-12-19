// Plugins (d21 "Plugins"): installed plugin packages, what they provide, compatibility, and enable / disable.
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

  const install = async () => {
    if (await act(() => installPlugin(source.trim()), `Installing ${source.trim()}; it starts disabled.`)) setSource('');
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
          size="small" placeholder="Package name or wheel URL" value={source} sx={{ width: 240, ...compactInputSx }}
          slotProps={{ htmlInput: { 'aria-label': 'Package name, wheel URL or git URL' } }}
          onChange={(e) => setSource(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter' && source.trim()) install(); }}
        />
        <Button variant="contained" onClick={() => (source.trim() ? install() : null)}>Install from Package…</Button>
      </PageHeading>

      {message && <Alert severity={message.severity} onClose={() => setMessage(null)}>{message.text}</Alert>}

      <SegmentedControl
        variant="pill" ariaLabel="Plugin kind" value={kind} onChange={setKind} sx={{ alignSelf: 'flex-start' }}
        options={[{ id: 'all', label: 'All' }, ...catalog.kinds]}
      />

      <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
        {shown.length === 0 && (
          <Typography variant="body2" color="text.secondary">
            {catalog.items.length ? 'No plugin of this kind.' : 'No plugins installed. Install one from a package name, wheel URL or git URL.'}
          </Typography>
        )}
        {shown.map((p) => <PluginCard key={p.id} plugin={p} onToggle={toggle} />)}
      </Box>

      <Callout tone="info" sx={{ lineHeight: 1.45 }}>
        Plugin code runs in a sandbox: its own container with no network unless the manifest asks for it and an owner
        approves. Components, stages and metrics show up in the palette and stage catalog once enabled.
      </Callout>
    </Box>
  );
}
