// The list pane: public hubs, then connected storage (connections and storage kinds not available yet).
import { Box, ButtonBase } from '@mui/material';
import SourceBadge from '../../components/ui/SourceBadge';

const NOTE = { coming_soon: 'coming soon', plugin: 'plugin' };
const ACCESS = { read_only: 'read only', read_write: 'read and write' };
const sec = { fontSize: 11, fontWeight: 600, color: 'text.secondary' };

export default function SourcesPane({ providers, connections, selected, browsing, onSelect, onBrowse, onEdit, onRemove }) {
  const hubs = providers.filter((p) => p.kind === 'hub');
  const storage = providers.filter((p) => p.kind === 'storage');
  const byId = Object.fromEntries(providers.map((p) => [p.id, p]));
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '2px', lineHeight: 'normal' }}>
      <Box sx={{ ...sec, p: '8px 10px 4px' }}>Public</Box>
      {hubs.map((p) => {
        const active = p.id === selected;
        const available = p.status === 'available';
        return (
          <ButtonBase
            key={p.id}
            disabled={!available}
            onClick={() => onSelect(p.id)}
            title={p.note || undefined}
            sx={{
              display: 'flex', gap: '8px', alignItems: 'center', p: '7px 10px', borderRadius: '7px', justifyContent: 'flex-start', fontFamily: 'inherit', fontSize: 13, lineHeight: 'normal',
              bgcolor: active ? 'primary.main' : 'transparent', color: active ? 'primary.contrastText' : 'text.primary',
              opacity: available || p.status === 'plugin' ? 1 : 0.55, '&.Mui-disabled': { pointerEvents: 'auto', cursor: 'default' }, '&:hover': { bgcolor: active ? 'primary.main' : 'action.hover' },
            }}
          >
            <SourceBadge code={p.badge} colorKey={p.id} color={p.badge_color} />
            <Box component="span" sx={{ flexGrow: 1, textAlign: 'left' }}>{p.name}</Box>
            {NOTE[p.status] && <Box component="span" sx={{ fontSize: 11 }}>{NOTE[p.status]}</Box>}
          </ButtonBase>
        );
      })}
      <Box sx={{ ...sec, p: '14px 10px 4px' }}>Connected storage</Box>
      {connections.map((c) => {
        const ok = c.status === 'connected';
        const provider = byId[c.provider_id];
        const browsable = Boolean(onBrowse) && c.browsable; // the backend says which kinds can be opened
        const active = browsing === c.id;
        return (
          <Box
            key={c.id}
            role={browsable ? 'button' : undefined}
            tabIndex={browsable ? 0 : undefined}
            aria-pressed={browsable ? active : undefined}
            aria-label={browsable ? `Browse ${c.display_uri ?? c.uri}` : undefined}
            onClick={browsable ? () => onBrowse(c) : undefined}
            onKeyDown={browsable ? (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onBrowse(c); } } : undefined}
            sx={{
              display: 'flex', flexDirection: 'column', gap: '1px', p: '7px 10px', borderRadius: '7px',
              cursor: browsable ? 'pointer' : 'default', bgcolor: active ? 'primary.main' : 'transparent',
              color: active ? 'primary.contrastText' : 'text.primary', '&:hover': browsable ? { bgcolor: active ? 'primary.main' : 'action.hover' } : undefined,
            }}
            title={c.detail || (browsable ? 'Browse and import files' : 'Browsing this kind of storage is not available yet')}
          >
            <Box sx={{ display: 'flex', gap: '8px', alignItems: 'center', fontSize: 13 }}>
              <SourceBadge code={provider?.badge || c.provider_id.slice(0, 2)} colorKey={c.provider_id} color={provider?.badge_color} />
              <Box component="span" sx={{ flexGrow: 1, overflowWrap: 'anywhere' }}>{c.display_uri ?? c.uri}</Box>
              {onEdit && <ButtonBase aria-label={`Edit ${c.display_uri ?? c.uri}`} onClick={(e) => { e.stopPropagation(); onEdit(c); }} sx={{ fontSize: 11, color: active ? 'inherit' : 'primary.dark' }}>Edit</ButtonBase>}
              {onRemove && <ButtonBase aria-label={`Remove ${c.display_uri ?? c.uri}`} onClick={(e) => { e.stopPropagation(); onRemove(c); }} sx={{ fontSize: 11, color: active ? 'inherit' : 'error.main' }}>Remove</ButtonBase>}
            </Box>
            <Box component="span" sx={{ fontSize: 11, color: active ? 'inherit' : ok ? 'success.main' : 'error.main', pl: '30px' }}>
              {`● ${ok ? `Connected · ${c.status_note || ACCESS[c.access]}` : c.detail || 'Error'}`}
            </Box>
          </Box>
        );
      })}
      {storage.filter((p) => p.status !== 'available').map((p) => (
        <Box key={p.id} sx={{ display: 'flex', flexDirection: 'column', gap: '1px', p: '7px 10px', borderRadius: '7px', opacity: 0.55 }}>
          <Box sx={{ display: 'flex', gap: '8px', alignItems: 'center', fontSize: 13 }}>
            <SourceBadge code={p.badge} colorKey={p.id} color={p.badge_color} />
            <Box component="span" sx={{ flexGrow: 1 }}>{p.name}</Box>
          </Box>
          <Box component="span" sx={{ fontSize: 11, color: 'text.secondary', pl: '30px' }}>{NOTE[p.status] ? `${NOTE[p.status].charAt(0).toUpperCase()}${NOTE[p.status].slice(1)}` : ''}</Box>
        </Box>
      ))}
      {!connections.length && <Box component="span" sx={{ fontSize: 11, color: 'text.secondary', px: '10px' }}>No storage connected.</Box>}
    </Box>
  );
}
