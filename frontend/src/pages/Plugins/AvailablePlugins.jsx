// The plugins that ship with the platform and are not installed yet (GET /plugins/available), each with an Install
// button. An installation runs on the server; the list is asked again until it ends. A server that cannot install says
// why, and the operator's command is always there to copy.
import { useEffect, useRef, useState } from 'react';
import { Accordion, AccordionDetails, AccordionSummary, Alert, Box, Button, LinearProgress, Typography } from '@mui/material';
import { Panel, useConfirm } from '../../components/ui';
import CodeBlock from '../../components/ui/CodeBlock';
import { errorText, useApiData } from '../../hooks/useApiData';
import { getAvailablePlugins, installAvailablePlugin } from './api';
import { installing, justInstalled } from './availability';

const POLL_MS = 2000;

function AvailablePlugin({ plugin, onInstall }) {
  const busy = plugin.install_state === 'installing';
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <Box sx={{ flex: 1, minWidth: 0 }}>
          <Typography sx={{ fontSize: 13, fontWeight: 600 }}>{plugin.label}</Typography>
          <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{plugin.description}</Typography>
          {plugin.needs && <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>Needs {plugin.needs}</Typography>}
        </Box>
        {plugin.can_install && (
          <Button size="small" variant="contained" disabled={busy} aria-label={`Install ${plugin.label}`} onClick={() => onInstall(plugin)}>
            {busy ? 'Installing…' : 'Install'}
          </Button>
        )}
      </Box>
      {busy && <LinearProgress aria-label={`Installing ${plugin.label}`} />}
      {plugin.install_state === 'failed' && (
        <Alert severity="error" sx={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>Could not install it: {plugin.install_message}</Alert>
      )}
      {!plugin.can_install && <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{plugin.cannot_install_reason}</Typography>}
      <Accordion disableGutters elevation={0} sx={{ '&::before': { display: 'none' } }}>
        <AccordionSummary sx={{ minHeight: 0, p: 0, '& .MuiAccordionSummary-content': { m: 0 } }}>
          <Typography sx={{ fontSize: 11, color: 'text.secondary', textDecoration: 'underline' }}>Install it by hand</Typography>
        </AccordionSummary>
        <AccordionDetails sx={{ p: '6px 0 0' }}>
          <CodeBlock title="Install" code={plugin.install_command} />
          <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>In a Docker image, build with PLUGINS=&quot;{plugin.name}&quot; (see backend/Dockerfile).</Typography>
        </AccordionDetails>
      </Accordion>
    </Box>
  );
}

export default function AvailablePlugins({ onInstalled }) {
  const { data, refreshing, reload } = useApiData(getAvailablePlugins);
  const [error, setError] = useState('');
  const [confirm, confirmDialog] = useConfirm();
  const before = useRef(null);

  useEffect(() => {
    if (!data) return;
    if (before.current && justInstalled(before.current, data).length) onInstalled();
    before.current = data;
  }, [data, onInstalled]);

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
    setError('');
    try {
      await installAvailablePlugin(plugin.name);
    } catch (err) {
      setError(errorText(err));
    }
    reload();
  };

  const missing = (data || []).filter((p) => !p.installed);
  if (!missing.length && !error) return null;
  return (
    <Panel title="Available to install" bodySx={{ p: '10px 14px', display: 'flex', flexDirection: 'column', gap: '14px' }}>
      {confirmDialog}
      {error && <Alert severity="error" onClose={() => setError('')}>{error}</Alert>}
      {missing.map((p) => <AvailablePlugin key={p.name} plugin={p} onInstall={install} />)}
    </Panel>
  );
}
