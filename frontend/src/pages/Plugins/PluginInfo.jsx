// What one plugin is: what it does and adds, what it needs, and where it came from. `plugin` is an item of GET /plugins or
// of GET /plugins/available; `control` is its switch or Install button.
import { Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, Typography } from '@mui/material';
import CodeBlock from '../../components/ui/CodeBlock';
import KeyValueList from '../../components/ui/KeyValueList';
import { MONO_STACK } from '../../components/Theme';

const heading = { fontSize: 12, fontWeight: 600, mb: '4px' };

export default function PluginInfo({ plugin, state, control, onClose }) {
  const { source } = plugin;
  return (
    <Dialog open onClose={onClose} maxWidth="sm" fullWidth aria-labelledby="plugin-info-title">
      <DialogTitle id="plugin-info-title" sx={{ fontSize: 15, display: 'flex', alignItems: 'center', gap: 1 }}>
        <Box component="span" sx={{ flexGrow: 1 }}>{plugin.label}</Box>
        {control}
      </DialogTitle>
      <DialogContent sx={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
        <Typography sx={{ fontSize: 13 }}>{plugin.description}</Typography>
        {plugin.error && <Alert severity="error" sx={{ overflowWrap: 'anywhere' }}>It failed to load: {plugin.error}</Alert>}
        {plugin.compatibility_message && <Alert severity="error">{plugin.compatibility_message}</Alert>}
        {plugin.adds.length > 0 && (
          <Box>
            <Typography component="h3" sx={heading}>What it adds</Typography>
            <KeyValueList labelWidth={150} rows={plugin.adds.map((a) => [a.label, a.items.join(', ')])} />
          </Box>
        )}
        <Box>
          <Typography component="h3" sx={heading}>Details</Typography>
          <KeyValueList
            labelWidth={150}
            rows={[
              ['State', state],
              ['Server needs', plugin.needs],
              ['Builds on', plugin.requires?.join(', ')],
              ['Asks for', plugin.permissions?.map((p) => `${p.id} (${p.detail})${p.approved ? ', approved' : ''}`).join('; ')],
              ['Version', plugin.version],
              ['Installed', plugin.installed_at && `${new Date(plugin.installed_at).toLocaleString()} by ${plugin.installed_by.name}`],
              ['Package', source && <Box component="span" sx={{ fontFamily: MONO_STACK, fontSize: 12 }}>{source.type}: {source.ref}</Box>],
            ]}
          />
        </Box>
        {plugin.install_command && (
          <Box>
            <Typography component="h3" sx={heading}>Install it by hand</Typography>
            <CodeBlock title="Install" code={plugin.install_command} />
            <Typography sx={{ fontSize: 11, color: 'text.secondary', mt: '4px' }}>In a Docker image, build with PLUGINS=&quot;{plugin.name}&quot; (see backend/Dockerfile).</Typography>
          </Box>
        )}
      </DialogContent>
      <DialogActions><Button variant="outlined" onClick={onClose}>Close</Button></DialogActions>
    </Dialog>
  );
}
