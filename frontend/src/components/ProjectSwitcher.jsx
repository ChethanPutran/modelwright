// The sidebar's project button (ISS-0045, ISS-0057): it names the open project and opens a menu of recent projects,
// like switching chats. Each project is a workspace the whole UI works in; opening one reloads the app so every
// page refetches in it.
import { useEffect, useState } from 'react';
import { Box, ButtonBase, Divider, ListItemIcon, ListItemText, Menu, MenuItem, Typography } from '@mui/material';
import {
  Add as AddIcon,
  FlagOutlined as WelcomeIcon,
  Folder as FolderIcon,
  FolderOpen as FolderOpenIcon,
  Inventory2Outlined as BundleIcon,
  SchoolOutlined as ClassroomIcon,
  ViewList as AllIcon,
} from '@mui/icons-material';
import { useNavigate } from 'react-router-dom';
import { PROJECT_MENU } from '../navigation/sections';
import { apiService } from '../services/api';
import { DEFAULT_PROJECT, getProjectId, isProjectChosen, newProjectStart, openProject, setProjectId } from '../services/project.js';
import ProjectDialog from './ProjectDialog.jsx';
import { DesignIcon } from './ui';

const SHOWN = 6; // the rest are on the projects page
// Pictures for the project menu's page rows (presentation only).
const PAGE_ICONS = { bundles: BundleIcon, classroom: ClassroomIcon, welcome: WelcomeIcon };

const displayName = (p) => (p.id === DEFAULT_PROJECT ? 'Default' : p.name);

export default function ProjectSwitcher({ onNavigate }) {
  const [projects, setProjects] = useState(null);
  const [creating, setCreating] = useState(false);
  const [anchor, setAnchor] = useState(null);
  const navigate = useNavigate();
  const chosen = isProjectChosen();
  const current = getProjectId(); // before a first choice this is default, but nothing is shown as open

  useEffect(() => {
    let cancelled = false;
    apiService.listProjects()
      .then((list) => {
        if (cancelled) return;
        setProjects(list);
        // A project that was deleted or that the user left: back to the projects page.
        if (chosen && !list.some((p) => p.id === current)) {
          setProjectId(DEFAULT_PROJECT);
          window.location.assign('/projects');
        }
      })
      .catch(() => !cancelled && setProjects([]));
    return () => { cancelled = true; };
  }, [chosen, current]);

  const named = (projects || [])
    .filter((p) => p.id !== DEFAULT_PROJECT)
    .sort((a, b) => String(b.created_at || '').localeCompare(String(a.created_at || '')));
  const defaultProject = (projects || []).find((p) => p.id === DEFAULT_PROJECT);
  // The open project is always listed, then the newest others.
  const shown = [
    ...named.filter((p) => p.id === current),
    ...named.filter((p) => p.id !== current).slice(0, SHOWN - (current === DEFAULT_PROJECT ? 0 : 1)),
  ];
  if (defaultProject) shown.push(defaultProject);
  const currentProject = (projects || []).find((p) => p.id === current);
  const label = !chosen ? 'Choose a project' : currentProject ? displayName(currentProject) : current;

  const close = () => setAnchor(null);
  const go = (fn) => () => { close(); fn(); onNavigate?.(); };

  return (
    <Box>
      <ButtonBase
        data-tour="project"
        onClick={(e) => setAnchor(e.currentTarget)}
        aria-haspopup="menu"
        aria-label={`Project: ${label}`}
        sx={{
          width: '100%', height: 36, px: 1.25, gap: 1, mb: 1, justifyContent: 'flex-start', borderRadius: '7px',
          border: 1, borderColor: 'divider', bgcolor: 'background.paper',
        }}
      >
        <DesignIcon name="folder" size={15} color="primary.main" />
        <Typography noWrap sx={{ fontSize: 13, fontWeight: 600, flexGrow: 1, textAlign: 'left' }}>{label}</Typography>
        <DesignIcon name="chevronUpDown" size={12} strokeWidth={2} color="text.secondary" />
      </ButtonBase>
      <Menu
        anchorEl={anchor}
        open={Boolean(anchor)}
        onClose={close}
        slotProps={{ paper: { sx: { width: 240, mt: 0.5 } } }}
      >
        {shown.map((p) => {
          const active = chosen && p.id === current;
          return (
            <MenuItem
              key={p.id}
              selected={active}
              dense
              onClick={go(() => (active ? navigate('/overview') : openProject(p.id)))}
            >
              <ListItemIcon>{active ? <FolderOpenIcon fontSize="small" /> : <FolderIcon fontSize="small" />}</ListItemIcon>
              <ListItemText primary={displayName(p)} slotProps={{ primary: { noWrap: true } }} />
            </MenuItem>
          );
        })}
        {shown.length > 0 && <Divider />}
        <MenuItem dense onClick={go(() => setCreating(true))}>
          <ListItemIcon><AddIcon fontSize="small" /></ListItemIcon>
          <ListItemText primary="New project…" />
        </MenuItem>
        <MenuItem dense onClick={go(() => navigate('/projects'))}>
          <ListItemIcon><AllIcon fontSize="small" /></ListItemIcon>
          <ListItemText primary="All projects" />
        </MenuItem>
        {chosen && <Divider />}
        {chosen && PROJECT_MENU.map((page) => {
          const Icon = PAGE_ICONS[page.id];
          return (
            <MenuItem key={page.id} dense onClick={go(() => navigate(page.path))}>
              <ListItemIcon>{Icon && <Icon fontSize="small" />}</ListItemIcon>
              <ListItemText primary={page.label} />
            </MenuItem>
          );
        })}
      </Menu>
      {creating && (
        <ProjectDialog open onClose={() => setCreating(false)} onDone={(saved, template) => openProject(saved.id, newProjectStart(saved, template))} />
      )}
    </Box>
  );
}
