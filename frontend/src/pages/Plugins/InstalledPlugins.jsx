// The installed plugins, each with its on/off switch and Uninstall. The kinds filter the list.
import { useState } from 'react';
import { Box, Button, Tooltip, Typography } from '@mui/material';
import FilterSelect from '../../components/ui/FilterSelect';
import Panel from '../../components/ui/Panel';
import ToggleSwitch from '../../components/ui/ToggleSwitch';
import PluginInfo from './PluginInfo';
import PluginRow from './PluginRow';
import { stateText } from './availability';

function PluginControl({ plugin, onToggle, onUninstall }) {
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: '10px', flexShrink: 0 }}>
      <Button size="small" variant="outlined" aria-label={`Uninstall ${plugin.label}`} onClick={() => onUninstall(plugin)}>Uninstall</Button>
      <Tooltip title={stateText(plugin)}>
        <span>
          <ToggleSwitch checked={plugin.enabled} disabled={!plugin.compatible} label={`Enable ${plugin.label}`} onChange={(next) => onToggle(plugin, next)} />
        </span>
      </Tooltip>
    </Box>
  );
}

export default function InstalledPlugins({ catalog, onToggle, onUninstall }) {
  const [kind, setKind] = useState('');
  const [openId, setOpenId] = useState(null);
  const { items } = catalog;
  // Only the kinds installed plugins have: the platform knows many more than fit in a row.
  const kinds = catalog.kinds.filter((k) => items.some((p) => p.kinds.includes(k.id)));
  const shown = kind ? items.filter((p) => p.kinds.includes(kind)) : items;
  const open = items.find((p) => p.id === openId);
  return (
    <Panel
      title={`Installed (${items.length})`}
      actions={kinds.length > 1 && <FilterSelect variant="inline" minWidth={150} label="Adds" value={kind} onChange={setKind} allLabel="Anything" options={kinds} />}
    >
      {shown.length === 0 && (
        <Typography variant="body2" color="text.secondary">{items.length ? 'No plugin of this kind.' : 'No plugins installed yet.'}</Typography>
      )}
      <Box component="ul" sx={{ listStyle: 'none', m: 0, p: 0 }}>
        {shown.map((p) => {
          const pending = p.permissions.filter((x) => !x.approved);
          return (
            <PluginRow key={p.id} id={p.id} label={p.label} description={p.description} muted={!p.compatible} onOpen={() => setOpenId(p.id)}
              control={<PluginControl plugin={p} onToggle={onToggle} onUninstall={onUninstall} />}>
              {!p.compatible && <Typography sx={{ fontSize: 11, color: 'error.main' }}>Incompatible{p.compatibility_message ? `: ${p.compatibility_message}` : ''}</Typography>}
              {p.status === 'failed' && <Typography sx={{ fontSize: 11, color: 'error.main', overflowWrap: 'anywhere' }}>Failed to load: {p.error || 'unknown error'}</Typography>}
              {pending.length > 0 && <Typography sx={{ fontSize: 11, color: 'warning.main' }}>Asks for: {pending.map((x) => `${x.id} (${x.detail})`).join(', ')}</Typography>}
            </PluginRow>
          );
        })}
      </Box>
      {open && <PluginInfo plugin={open} state={stateText(open)} control={<PluginControl plugin={open} onToggle={onToggle} onUninstall={onUninstall} />} onClose={() => setOpenId(null)} />}
    </Panel>
  );
}
