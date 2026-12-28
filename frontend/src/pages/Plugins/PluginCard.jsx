// One installed plugin: what it provides, where it came from, whether it fits this platform, why it failed to load
// (status 'failed'), and its on/off switch.
import { Box, Paper, Tooltip, Typography } from '@mui/material';
import InitialsAvatar from '../../components/ui/InitialsAvatar';
import Tag from '../../components/ui/Tag';
import ToggleSwitch from '../../components/ui/ToggleSwitch';
import { MONO_STACK } from '../../components/Theme';

export default function PluginCard({ plugin, onToggle }) {
  const { compatible, enabled } = plugin;
  const pending = plugin.permissions.filter((p) => !p.approved);
  let tip = enabled ? 'Enabled' : 'Disabled';
  if (!compatible) tip = 'Cannot enable: incompatible';
  else if (plugin.status === 'failed') tip = 'Enabled, but it failed to load: see the error';
  return (
    <Paper variant="outlined" sx={{ borderRadius: '10px', p: '12px 14px', display: 'flex', alignItems: 'center', gap: '14px', opacity: compatible ? 1 : 0.75 }}>
      <InitialsAvatar name={plugin.name} id={plugin.id} size={36} fontSize={13} variant="rounded" muted={!compatible} />
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '3px', flexGrow: 1, minWidth: 0 }}>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap' }}>
          <Typography sx={{ fontSize: 13, fontWeight: 600 }}>{plugin.name}</Typography>
          <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>{plugin.version}</Typography>
          {plugin.kinds.map((k) => <Tag key={k} label={k.replace(/_/g, ' ')} sx={{ fontSize: 10, bgcolor: 'gridline', color: 'text.secondary' }} />)}
        </Box>
        <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{plugin.description}</Typography>
        <Typography sx={{ fontSize: 11, lineHeight: '1.55 !important', color: 'text.secondary', fontFamily: MONO_STACK }}>{`${plugin.source.type}: ${plugin.source.ref}`}</Typography>
        {plugin.requires?.length > 0 && (
          <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>Needs: {plugin.requires.join(', ')}</Typography>
        )}
        {plugin.status === 'failed' && (
          <Typography sx={{ fontSize: 11, color: 'error.main' }}>Failed to load: {plugin.error || 'unknown error'}</Typography>
        )}
        {pending.length > 0 && (
          <Typography sx={{ fontSize: 11, color: 'warning.main' }}>
            Asks for: {pending.map((p) => `${p.id} (${p.detail})`).join(', ')}
          </Typography>
        )}
      </Box>
      <Typography sx={{ fontSize: 12, width: 150, flexShrink: 0, color: compatible ? 'success.main' : 'error.main' }}>
        {compatible ? '✓' : '✕'} {compatible ? 'Compatible' : `Incompatible${plugin.compatibility_message ? `: ${plugin.compatibility_message}` : ''}`}
      </Typography>
      <Tooltip title={tip}>
        <span>
          <ToggleSwitch checked={enabled} disabled={!compatible} label={`Enable ${plugin.name}`} onChange={(next) => onToggle(plugin, next)} />
        </span>
      </Tooltip>
    </Paper>
  );
}
