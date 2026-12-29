// The sidebar of the projects home (the Main design): a New Project button, the projects (GET /projects), the
// workspace-wide Platform rows and the executor line (GET /workspace/sidebar). Every other screen has the project
// sidebar of Navigation.
import { useCallback, useEffect } from 'react';
import { Box, ButtonBase, IconButton, List, Tooltip, Typography } from '@mui/material';
import { MenuOpen as HideSidebarIcon } from '@mui/icons-material';
import { useNavigate } from 'react-router-dom';
import { DesignIcon, SourceListRow } from './ui';
import SidebarFooter from './SidebarFooter.jsx';
import { apiService } from '../services/api.jsx';
import { useApiData } from '../hooks/useApiData.js';
import { getProjectId, isDefaultProject, onProjectsChanged, openProject, orderProjects, projectLabel } from '../services/project.js';
import { HOME_PLATFORM, forRole, itemHref } from '../navigation/sections.js';
import usePermissions from '../hooks/usePermissions.js';

// The design's 240 px pane grows by 0.6 px in its 1398 px window (flex: 1 1 240px beside flex: 999 1 560px).
export const HOME_SIDEBAR_WIDTH = 240.6;

// The sidebar's icons have square line ends, unlike the source list's.
const SQUARE_ENDS = { strokeLinecap: 'butt', strokeLinejoin: 'miter' };

function SectionLabel({ children, pt }) {
  return (
    <Typography component="div" sx={{ fontSize: 12, fontWeight: 600, lineHeight: 'normal', color: 'text.secondary', p: `${pt}px 10px 4px` }}>
      {children}
    </Typography>
  );
}

export default function ProjectsHomeSidebar({ status, dotColor, onNavigate, onHide }) {
  const navigate = useNavigate();
  const admin = usePermissions().can('admin', true);
  const loadProjects = useCallback(() => apiService.listProjects(), []);
  const { data, reload } = useApiData(loadProjects);
  const projects = orderProjects(data);
  useEffect(() => onProjectsChanged(reload), [reload]);
  const go = (fn) => () => { fn(); onNavigate?.(); };

  return (
    // The design's window is 2 px taller than the screen (its border lies outside min-height), hence 12 px at the bottom.
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px', height: '100%', p: '14px 10px 12px', boxSizing: 'border-box' }}>
      {/* The macOS window buttons' row of the design. */}
      <Box sx={{ height: 30, flexShrink: 0, display: 'flex', justifyContent: 'flex-end', alignItems: 'center' }}>
        {onHide && (
          <Tooltip title="Hide sidebar">
            <IconButton size="small" aria-label="Hide sidebar" onClick={onHide} sx={{ color: 'text.secondary', display: { xs: 'none', sm: 'inline-flex' } }}>
              <HideSidebarIcon fontSize="small" />
            </IconButton>
          </Tooltip>
        )}
      </Box>
      <ButtonBase
        onClick={go(() => navigate('/projects?new=1'))}
        sx={{
          justifyContent: 'flex-start', gap: '8px', height: 32, px: '10px', mb: '10px', flexShrink: 0, boxSizing: 'border-box',
          border: 1, borderColor: 'line.control', bgcolor: 'background.paper', borderRadius: '7px', fontFamily: 'inherit', fontSize: 13, color: 'text.primary',
        }}
      >
        <DesignIcon name="plus" size={14} strokeWidth={2} sx={{ strokeLinejoin: 'miter' }} />
        New Project
      </ButtonBase>
      <List dense disablePadding component="nav" aria-label="Projects" sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
        <SectionLabel pt={8}>Projects</SectionLabel>
        {projects.map((p) => (
          <SourceListRow
            key={p.id}
            icon="folder"
            label={projectLabel(p)}
            height={30}
            iconColor={isDefaultProject(p) ? 'text.tertiary' : 'primary.main'}
            iconSx={SQUARE_ENDS}
            onClick={go(() => openProject(p.id))}
          />
        ))}
      </List>
      <List dense disablePadding component="nav" aria-label="Platform" sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
        <SectionLabel pt={16}>Platform</SectionLabel>
        {forRole(HOME_PLATFORM, admin).map((item) => (
          <SourceListRow
            key={item.id}
            icon={item.icon}
            label={item.label}
            height={30}
            iconColor="text.secondary"
            iconSx={SQUARE_ENDS}
            onClick={go(() => openProject(getProjectId(), itemHref(item)))}
          />
        ))}
      </List>
      <Box sx={{ mt: 'auto' }}>
        <SidebarFooter status={status} dotColor={dotColor} onNavigate={onNavigate} />
      </Box>
    </Box>
  );
}
