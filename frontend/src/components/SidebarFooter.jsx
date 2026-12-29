// The sidebar's footer: who you are (a menu to edit your profile or sign out) and four icon buttons, with their
// names in tooltips: the machine status (opens Compute), search (the command palette), settings and help.
import { useState } from 'react';
import { Box, ButtonBase, Divider, IconButton, ListItemIcon, ListItemText, Menu, MenuItem, Tooltip, Typography } from '@mui/material';
import { EditOutlined, Logout, MemoryOutlined, SearchOutlined, SettingsOutlined } from '@mui/icons-material';
import { useNavigate } from 'react-router-dom';
import InitialsAvatar from './ui/InitialsAvatar';
import HelpMenu from './HelpMenu.jsx';
import ProfileDialog from './ProfileDialog.jsx';
import { openCommandPalette } from './commandPalette/openPalette.js';
import { apiService } from '../services/api.jsx';
import { signOutUser } from '../services/auth.js';
import { useApiData } from '../hooks/useApiData.js';
import usePermissions from '../hooks/usePermissions.js';

const iconSx = { color: 'text.secondary', width: 32, height: 32 };

export default function SidebarFooter({ status, dotColor, onNavigate }) {
  const navigate = useNavigate();
  const { data: me, reload } = useApiData(() => apiService.getMe(), 'me');
  const [anchor, setAnchor] = useState(null);
  const [editing, setEditing] = useState(false);
  const go = (fn) => () => { fn(); onNavigate?.(); };
  const admin = usePermissions().can('admin', true); // Compute and Settings are for platform admins

  // Single sign-on and the bootstrap admin have no profile of their own to edit (the server refuses the same).
  const editable = Boolean(me?.user_id) && me?.via === 'token';
  const whyNot = me?.via === 'oidc' ? 'Managed by your sign-in provider' : 'Sign in as a user to edit';
  const signOut = async () => {
    let config = null;
    try { config = await apiService.getAuthConfig(); } catch { /* sign out locally */ }
    signOutUser(me, config);
  };

  return (
    <Box sx={{ borderTop: 1, borderColor: 'divider', pt: '8px', display: 'flex', flexDirection: 'column', gap: '6px' }}>
      {me && (
        <ButtonBase onClick={(e) => setAnchor(e.currentTarget)} aria-label="Profile menu" aria-haspopup="menu"
          sx={{ display: 'flex', justifyContent: 'flex-start', gap: '10px', p: '6px 8px', borderRadius: '7px', textAlign: 'left', '&:hover': { bgcolor: 'action.hover' } }}>
          <InitialsAvatar name={me.name} id={me.user_id || me.subject} size={28} />
          <Box sx={{ minWidth: 0, flex: 1 }}>
            <Typography noWrap sx={{ fontSize: 13, fontWeight: 600, lineHeight: 1.25 }}>{me.name}</Typography>
            <Typography noWrap sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 1.25 }}>{me.email || me.role}</Typography>
          </Box>
        </ButtonBase>
      )}
      <Box data-tour="tools" sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', px: '4px' }}>
        {admin && (
          <Tooltip title={status?.label || 'Machine'} placement="top">
            <IconButton data-tour="compute" aria-label={status?.label || 'Machine'} onClick={go(() => navigate('/compute'))} sx={{ ...iconSx, position: 'relative' }}>
              <MemoryOutlined fontSize="small" />
              <Box component="span" sx={{ position: 'absolute', top: 6, right: 6, width: 8, height: 8, borderRadius: '50%', bgcolor: dotColor || 'text.disabled', border: 1, borderColor: 'background.paper' }} />
            </IconButton>
          </Tooltip>
        )}
        <Tooltip title="Search (⌘K)" placement="top">
          <IconButton data-tour="search" aria-label="Search" onClick={go(openCommandPalette)} sx={iconSx}><SearchOutlined fontSize="small" /></IconButton>
        </Tooltip>
        {admin && (
          <Tooltip title="Settings" placement="top">
            <IconButton data-tour="settings" aria-label="Settings" onClick={go(() => navigate('/settings'))} sx={iconSx}><SettingsOutlined fontSize="small" /></IconButton>
          </Tooltip>
        )}
        <HelpMenu onNavigate={onNavigate} buttonSx={iconSx} />
      </Box>

      <Menu anchorEl={anchor} open={Boolean(anchor)} onClose={() => setAnchor(null)}
        anchorOrigin={{ vertical: 'top', horizontal: 'left' }} transformOrigin={{ vertical: 'bottom', horizontal: 'left' }}>
        {me && (
          <Box sx={{ px: 2, py: 1, minWidth: 200 }}>
            <Typography sx={{ fontSize: 13, fontWeight: 600 }}>{me.name}</Typography>
            <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{me.email || 'No email'}</Typography>
            <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>Role: {me.role}</Typography>
          </Box>
        )}
        <Divider />
        <MenuItem disabled={!editable} onClick={() => { setAnchor(null); setEditing(true); }}>
          <ListItemIcon><EditOutlined fontSize="small" /></ListItemIcon>
          <ListItemText primary="Edit profile…" secondary={editable || !me ? null : whyNot} />
        </MenuItem>
        {me?.auth_enabled && (
          <MenuItem onClick={() => { setAnchor(null); signOut(); }}>
            <ListItemIcon><Logout fontSize="small" /></ListItemIcon>
            <ListItemText primary="Sign out" />
          </MenuItem>
        )}
        {me && !me.auth_enabled && (
          <MenuItem disabled><ListItemText secondary="Sign-in is off on this server" /></MenuItem>
        )}
      </Menu>
      {editing && me && (
        <ProfileDialog me={me} onClose={() => setEditing(false)} onSaved={() => { setEditing(false); reload(); }} />
      )}
    </Box>
  );
}
