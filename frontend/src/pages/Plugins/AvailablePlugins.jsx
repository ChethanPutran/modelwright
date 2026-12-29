// The plugins that ship with the platform and are not installed yet (GET /plugins/available), each with an Install
// button. An installation runs on the server; the list is asked again until it ends. A server that cannot install says
// why, and a plugin's info has the operator's command to copy.
import { useEffect, useRef, useState } from 'react';
import { Alert, Box, Button, LinearProgress, Typography } from '@mui/material';
import { Panel, useConfirm } from '../../components/ui';
import { errorText, useApiData } from '../../hooks/useApiData';
import { getAvailablePlugins, installAvailablePlugin } from './api';
import { installing, justFailedInstall, justInstalled } from './availability';
import PluginInfo from './PluginInfo';
import PluginRow from './PluginRow';

const POLL_MS = 2000;

function InstallButton({ plugin, onInstall }) {
  const busy = plugin.install_state === 'installing';
  return plugin.can_install && (
    <Button size="small" variant="contained" disabled={busy} aria-label={`Install ${plugin.label}`} onClick={() => onInstall(plugin)} sx={{ flexShrink: 0 }}>
      {busy ? 'Installing…' : 'Install'}
    </Button>
  );
}

export default function AvailablePlugins({ onInstalled, onMessage, installedCount }) {
  const { data, error: loadError, refreshing, reload } = useApiData(getAvailablePlugins);
  const [openName, setOpenName] = useState(null);
  const [confirm, confirmDialog] = useConfirm();
  const before = useRef(null);

  useEffect(() => {
    if (!data) return;
    if (before.current && justInstalled(before.current, data).length) onInstalled();
    const failed = justFailedInstall(before.current, data);
    if (failed.length) onMessage({ severity: 'error', text: failed.map((p) => `Could not install ${p.label}: ${p.install_message}`).join('\n') });
    before.current = data;
  }, [data, onInstalled, onMessage]);

  // One was uninstalled (or found): it moves between the two lists.
  const count = useRef(installedCount);
  useEffect(() => {
    if (count.current === installedCount) return;
    count.current = installedCount;
    reload();
  }, [installedCount, reload]);

  // Ask again while one is being installed. An answer that failed is asked for again too: a busy server may miss one.
  useEffect(() => {
    if (refreshing || !installing(data || before.current)) return undefined;
    const timer = setTimeout(reload, POLL_MS);
    return () => clearTimeout(timer);
  }, [data, refreshing, reload]);

  const install = async (plugin) => {
    const ok = await confirm({
      title: `Install ${plugin.label}?`,
      message: 'Its code runs inside the platform, for every project. The server may download packages it needs.',
      confirmLabel: 'Install',
    });
    if (!ok) return;
    onMessage(null);
    try {
      await installAvailablePlugin(plugin.name);
    } catch (err) {
      onMessage({ severity: 'error', text: `Could not install ${plugin.label}: ${errorText(err)}` });
    }
    reload();
  };

  const missing = (data || []).filter((p) => !p.installed);
  const open = missing.find((p) => p.name === openName);
  return (
    <Panel title={data ? `Available to install (${missing.length})` : 'Available to install'}>
      {confirmDialog}
      {!data && !loadError && <LinearProgress />}
      {!data && loadError && <Alert severity="error">Could not load the list: {loadError}</Alert>}
      {data && !missing.length && <Typography variant="body2" sx={{
        color: "text.secondary"
      }}>Every plugin that ships with Modelwright is installed.</Typography>}
      <Box component="ul" sx={{ listStyle: 'none', m: 0, p: 0 }}>
        {missing.map((p) => (
          <PluginRow key={p.name} id={p.name} label={p.label} description={p.description} onOpen={() => setOpenName(p.name)}
            control={<InstallButton plugin={p} onInstall={install} />}>
            {p.needs && <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>Needs {p.needs}</Typography>}
            {p.install_state === 'installing' && <LinearProgress aria-label={`Installing ${p.label}`} />}
            {p.install_state === 'failed' && (
              <Alert severity="error" sx={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>Could not install it: {p.install_message}</Alert>
            )}
            {!p.can_install && <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{p.cannot_install_reason}</Typography>}
          </PluginRow>
        ))}
      </Box>
      {open && <PluginInfo plugin={open} state="Not installed" control={<InstallButton plugin={open} onInstall={install} />} onClose={() => setOpenName(null)} />}
    </Panel>
  );
}
