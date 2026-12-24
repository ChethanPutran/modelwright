// The first-party plugins that are not installed yet (GET /plugins/available), each with the command that installs
// it. The platform never downloads plugin code: an operator runs the command, restarts the API and presses "Find
// installed plugin".
import { Box, Typography } from '@mui/material';
import { Panel } from '../../components/ui';
import CodeBlock from '../../components/ui/CodeBlock';
import { useApiData } from '../../hooks/useApiData';
import { getAvailablePlugins } from './api';

export default function AvailablePlugins() {
  const { data } = useApiData(getAvailablePlugins);
  const missing = (data || []).filter((p) => !p.installed);
  if (!missing.length) return null;
  return (
    <Panel title="Available to install" bodySx={{ p: '10px 14px', display: 'flex', flexDirection: 'column', gap: '12px' }}>
      {missing.map((p) => (
        <Box key={p.name} sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
          <Typography sx={{ fontSize: 13, fontWeight: 600 }}>{p.label}</Typography>
          <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{p.description}</Typography>
          <CodeBlock title="Install" code={p.install_command} />
          <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>In a Docker image, build with PLUGINS=&quot;{p.name}&quot; (see backend/Dockerfile).</Typography>
        </Box>
      ))}
    </Panel>
  );
}
