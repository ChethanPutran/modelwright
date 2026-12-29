// src/components/Navigation.jsx
// The app shell, macOS style: a source-list sidebar (project button, Data / Build / Train / Ship / Admin sections, Access and
// Settings at the bottom) and a 52 px toolbar with the screen title. The sections live in navigation/sections.js.
import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AppBar, Toolbar, Typography, Drawer, List, IconButton, Box, ButtonBase, Tooltip,
  useTheme, useMediaQuery,
} from '@mui/material';
import {
  ArrowBack as AllProjectsIcon,
  DarkModeOutlined as DarkModeIcon,
  LightModeOutlined as LightModeIcon,
  Menu as MenuIcon,
  MenuOpen as HideSidebarIcon,
  ViewSidebarOutlined as ShowSidebarIcon,
} from '@mui/icons-material';
import { Link as RouterLink, useNavigate, useLocation } from 'react-router-dom';
import ProjectSwitcher from './ProjectSwitcher';
import ProjectsHomeSidebar, { HOME_SIDEBAR_WIDTH } from './ProjectsHomeSidebar.jsx';
import NotificationsButton from './notifications/NotificationsButton.jsx';
import CommandPalette from './commandPalette/CommandPalette.jsx';
import SidebarFooter from './SidebarFooter.jsx';
import FloatingAssistant from './assistant/FloatingAssistant.jsx';
import GuidedProject from './guide/GuidedProject.jsx';
import ProductTour from './tour/ProductTour.jsx';
import { currentStep, pointsIntoSidebar, useTourStore } from './tour/tourStore.js';
import { isProjectChosen } from '../services/project.js';
import { SECTIONS, activeItemId, itemHref, pageTitle, backLink, visibleRows } from '../navigation/sections.js';
import { PageChromeContext, SourceListRow, ToolbarSlotContext } from './ui';
import { apiService } from '../services/api.jsx';
import { useApiData } from '../hooks/useApiData.js';

export const SIDEBAR_WIDTH = 232;
const COLLAPSED_KEY = 'modelwright.sidebarCollapsed';
// The toolbar is 52 px including its 1 px bottom border, as in the designs.
export const TOOLBAR_HEIGHT = 52;

// Colour of the workspace status dot, by tone.
const TONE_DOT = { success: 'home.statusDot', warning: 'warning.main', error: 'error.main', neutral: 'text.disabled' };

const Navigation = ({ children, isDarkMode = false, onToggleTheme }) => {
  const [mobileOpen, setMobileOpen] = useState(false);
  // The desktop sidebar can be hidden; the choice is kept in this browser.
  const [hidden, setCollapsed] = useState(() => window.localStorage.getItem(COLLAPSED_KEY) === '1');
  // The tour's steps point into the project sidebar, so it is shown while they run, also when it is hidden.
  const touring = useTourStore((s) => Boolean(currentStep(s)));
  const tourInSidebar = useTourStore(pointsIntoSidebar);
  const collapsed = hidden && !touring;
  const setSidebarCollapsed = (value) => {
    setCollapsed(value);
    window.localStorage.setItem(COLLAPSED_KEY, value ? '1' : '0');
  };
  // The element pages render their toolbar actions into (<ToolbarActions>).
  const [toolbarSlot, setToolbarSlot] = useState(null);
  // A screen's own heading (<PageHeading>) and list pane (<ListPane>, its width), in place of the plain title.
  const [heading, setHeading] = useState(null);
  const [listSlot, setListSlot] = useState(null);
  const [listWidth, setListWidth] = useState(0);
  // Controls a heading shows right after the title (<PageHeading beside>), e.g. a view switcher.
  const [besideSlot, setBesideSlot] = useState(null);
  // The inspector pane on the right of a screen (<InspectorPane>), full height like the list pane.
  const [inspectorSlot, setInspectorSlot] = useState(null);
  const [inspectorWidth, setInspectorWidth] = useState(0);
  // The toolbar's height: 52 px, more when a heading lets its actions wrap to a second row (<PageHeading wrap>).
  const [appBar, setAppBar] = useState(null);
  const [toolbarHeight, setToolbarHeight] = useState(TOOLBAR_HEIGHT);
  useEffect(() => {
    if (!appBar || typeof ResizeObserver === 'undefined') return undefined;
    const observer = new ResizeObserver(() => setToolbarHeight(Math.round(appBar.getBoundingClientRect().height) || TOOLBAR_HEIGHT));
    observer.observe(appBar);
    return () => observer.disconnect();
  }, [appBar]);
  const wrap = Boolean(heading?.wrap);
  const chrome = useMemo(
    () => ({ setHeading, listSlot, setListWidth, besideSlot, inspectorSlot, setInspectorWidth }),
    [listSlot, besideSlot, inspectorSlot],
  );
  const location = useLocation();
  // The tour shows every page, also before a project is opened.
  const chosen = touring || isProjectChosen();
  // The projects home has its own sidebar (projects, Platform rows); until a project is opened every route shows the
  // projects page (ISS-0057), so it has that sidebar too.
  const home = !touring && (!chosen || location.pathname === '/projects');
  const sidebarWidth = collapsed ? 0 : home ? HOME_SIDEBAR_WIDTH : SIDEBAR_WIDTH;
  // As in the designs, the list pane's width (250 px) excludes its 1 px right border.
  const paneWidth = listWidth ? listWidth + 1 : 0;
  const contentLeft = sidebarWidth + paneWidth;
  // The inspector pane's width likewise excludes its 1 px left border.
  const inspectorOuter = inspectorWidth ? inspectorWidth + 1 : 0;
  const contentWidth = `calc(100% - ${contentLeft + inspectorOuter}px)`;
  const theme = useTheme();
  const isMobile = useMediaQuery(theme.breakpoints.down('sm'));
  const navigate = useNavigate();
  // Item counts and the status lines under the sections (GET /workspace/sidebar).
  const loadSummary = useCallback(() => apiService.getSidebarSummary(), []);
  const summaryLoad = useApiData(loadSummary);
  const summary = summaryLoad.data;
  // Counts change when a screen creates or deletes something, so they are read again on every navigation.
  const reloadSidebar = summaryLoad.reload;
  useEffect(() => { reloadSidebar(); }, [location.pathname, reloadSidebar]);
  const counts = summary?.counts || {};

  // Until a project is opened every route shows the projects page (ISS-0057).
  const activeId = chosen ? activeItemId(location.pathname, location.search) : null;
  const title = chosen ? pageTitle(location.pathname, location.search) : 'Projects';

  const back = !chosen ? null : heading?.backTo ? { to: heading.backTo, label: heading.backLabel } : backLink(location.pathname);

  const open = (item) => {
    navigate(itemHref(item));
    if (isMobile) setMobileOpen(false);
  };
  const goTo = (path) => () => open({ path });

  // The top 26 px of the designs' sidebar hold the macOS window buttons; the space is kept so rows line up.
  const sidebar = home ? (
    <ProjectsHomeSidebar
      status={summary?.executor}
      dotColor={TONE_DOT[summary?.executor?.tone] || 'text.disabled'}
      onNavigate={() => isMobile && setMobileOpen(false)}
      onHide={() => setSidebarCollapsed(true)}
    />
  ) : (
    <Box sx={{ display: 'flex', flexDirection: 'column', height: '100%', px: 1.25, pt: '40px', pb: '12px', boxSizing: 'border-box' }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: '4px', mb: '8px' }}>
        <ButtonBase
          onClick={goTo('/projects')}
          aria-label="All projects"
          data-tour="access"
          sx={{ flex: 1, justifyContent: 'flex-start', gap: '6px', height: 28, px: '8px', borderRadius: '6px', fontFamily: 'inherit', fontSize: 12, color: 'text.secondary', '&:hover': { bgcolor: 'action.hover' } }}
        >
          <AllProjectsIcon sx={{ fontSize: 16 }} />
          All projects
        </ButtonBase>
        <Tooltip title="Hide sidebar">
          <IconButton size="small" aria-label="Hide sidebar" onClick={() => setSidebarCollapsed(true)} sx={{ color: 'text.secondary', display: { xs: 'none', sm: 'inline-flex' } }}>
            <HideSidebarIcon fontSize="small" />
          </IconButton>
        </Tooltip>
      </Box>
      <ProjectSwitcher onNavigate={() => isMobile && setMobileOpen(false)} />
      {SECTIONS.map((section) => (
          <List
            key={section.id}
            data-tour={section.id}
            dense
            disablePadding
            component="nav"
            aria-label={section.label || 'Project'}
          >
            {section.label && (
              <Typography
                component="div"
                sx={{ fontSize: 12, fontWeight: 600, lineHeight: 'normal', color: 'text.secondary', p: '9px 10px 3px' }}
              >
                {section.label}
              </Typography>
            )}
            {visibleRows(section, activeId).map((item) => (
              <SourceListRow
                key={item.id}
                tourTarget={item.id}
                nested={item.nested}
                icon={item.icon}
                label={item.label}
                count={counts[item.id]}
                active={item.id === activeId}
                onClick={() => open(item)}
              />
            ))}
          </List>
      ))}
      <Box sx={{ flexGrow: 1 }} />
      <SidebarFooter status={summary?.status} dotColor={TONE_DOT[summary?.status?.tone] || 'text.disabled'} onNavigate={() => isMobile && setMobileOpen(false)} />
    </Box>
  );

  const drawerPaper = { boxSizing: 'border-box', width: sidebarWidth };

  return (
    <>
      <AppBar
        ref={setAppBar}
        data-tour-page
        position="fixed"
        sx={{
          width: { sm: contentWidth },
          ml: { sm: `${contentLeft}px` },
          right: { sm: inspectorOuter },
          zIndex: theme.zIndex.drawer + 1,
        }}
      >
        <Toolbar variant="dense" disableGutters sx={{ minHeight: `${TOOLBAR_HEIGHT - 1}px !important`, px: home ? '20px' : '16px', py: '8px', gap: home ? '12px' : '10px', flexWrap: { xs: 'wrap', sm: wrap ? 'wrap' : 'nowrap' } }}>
          <IconButton
            color="inherit"
            aria-label="open sidebar"
            edge="start"
            onClick={() => setMobileOpen((v) => !v)}
            sx={{ display: { sm: 'none' } }}
          >
            <MenuIcon />
          </IconButton>
          {collapsed && (
            <Tooltip title="Show sidebar">
              <IconButton aria-label="Show sidebar" onClick={() => setSidebarCollapsed(false)} sx={{ display: { xs: 'none', sm: 'inline-flex' }, color: 'text.secondary' }}>
                <ShowSidebarIcon fontSize="small" />
              </IconButton>
            </Tooltip>
          )}
          {back && (
            <Box sx={{ display: 'flex', alignItems: 'center', gap: '10px', flexShrink: 0, lineHeight: 'normal' }}>
              <Box component={RouterLink} to={back.to} aria-label={`Back to ${back.label}`} sx={{ fontSize: 12, color: 'primary.dark', textDecoration: 'none' }}>‹ {back.label}</Box>
              <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>›</Box>
            </Box>
          )}
          <Box sx={{ display: heading?.untitled ? 'none' : 'flex', flexDirection: 'column', minWidth: 0 }}>
            <Typography component="h1" sx={{ fontSize: 13, fontWeight: 600, lineHeight: 'normal', display: 'flex', alignItems: 'center', gap: 1 }} noWrap>
              {heading?.title || title}
              {heading?.tag && (
                <Box component="span" sx={{ fontSize: 12, fontWeight: 700, color: 'secondary.main', bgcolor: 'background.secondaryTint', px: '6px', py: '1px', borderRadius: '4px' }}>
                  {heading.tag}
                </Box>
              )}
            </Typography>
            {heading?.subtitle && (
              <Typography component="div" sx={{ fontSize: 12, lineHeight: 'normal', color: 'text.secondary' }} noWrap>{heading.subtitle}</Typography>
            )}
          </Box>
          <Box ref={setBesideSlot} sx={{ display: 'flex', alignItems: 'center', '&:empty': { display: 'none' } }} />
          <Box sx={{ flexGrow: 1 }} />
          {/* Wrapping (always on a phone), each action is an item of the toolbar row itself, so only the ones that do not fit move down. */}
          <Box ref={setToolbarSlot} sx={{ display: { xs: 'contents', sm: wrap ? 'contents' : 'flex' }, alignItems: 'center', gap: '10px' }} />
          {onToggleTheme && (
            <Tooltip title={isDarkMode ? 'Switch to light theme' : 'Switch to dark theme'}>
              <IconButton size="small" aria-label={isDarkMode ? 'Switch to light theme' : 'Switch to dark theme'} onClick={onToggleTheme} sx={{ color: 'text.secondary' }}>
                {isDarkMode ? <LightModeIcon fontSize="small" /> : <DarkModeIcon fontSize="small" />}
              </IconButton>
            </Tooltip>
          )}
          {chosen && <NotificationsButton />}
          {chosen && <CommandPalette isDarkMode={isDarkMode} onToggleTheme={onToggleTheme} />}
        </Toolbar>
      </AppBar>

      <Box component="nav" sx={{ width: { sm: sidebarWidth }, flexShrink: { sm: 0 } }} aria-label="Sidebar">
        {touring ? (
          // Not a modal while the tour runs: the tour is one itself and holds the focus.
          <Drawer
            variant="persistent"
            open={tourInSidebar}
            sx={{ display: { xs: 'block', sm: 'none' }, '& .MuiDrawer-paper': { ...drawerPaper, zIndex: theme.zIndex.drawer + 2 } }}
          >
            {sidebar}
          </Drawer>
        ) : (
          <Drawer
            variant="temporary"
            open={mobileOpen}
            onClose={() => setMobileOpen(false)}
            ModalProps={{ keepMounted: true }}
            sx={{ display: { xs: 'block', sm: 'none' }, '& .MuiDrawer-paper': drawerPaper }}
          >
            {sidebar}
          </Drawer>
        )}
        <Drawer
          variant="permanent"
          open
          sx={{ display: { xs: 'none', sm: collapsed ? 'none' : 'block' }, '& .MuiDrawer-paper': drawerPaper }}
        >
          {sidebar}
        </Drawer>
      </Box>

      {/* The list pane of a list-and-detail screen; empty (0 px) on other screens. */}
      <Box
        ref={setListSlot}
        aria-label="List"
        data-tour-page
        sx={{
          display: listWidth ? 'block' : 'none',
          position: { xs: 'static', sm: 'fixed' },
          top: 0,
          bottom: 0,
          left: { sm: sidebarWidth },
          width: { xs: '100%', sm: paneWidth },
          mt: { xs: `${toolbarHeight}px`, sm: 0 },
          // On a phone the panes stack above the content; a long list scrolls inside its box.
          maxHeight: { xs: 320, sm: 'none' },
          overflowY: { xs: 'auto', sm: 'visible' },
          bgcolor: 'background.listPane',
          borderRight: 1,
          borderColor: 'divider',
          boxSizing: 'border-box',
        }}
      />

      {/* The inspector pane of a screen; empty (0 px) on other screens. */}
      <Box
        ref={setInspectorSlot}
        aria-label="Inspector"
        data-tour-page
        sx={{
          display: inspectorWidth ? 'block' : 'none',
          position: { xs: 'static', sm: 'fixed' },
          top: 0,
          bottom: 0,
          right: 0,
          width: { xs: '100%', sm: inspectorOuter },
          mt: { xs: listWidth ? 0 : `${toolbarHeight}px`, sm: 0 },
          bgcolor: 'background.inspector',
          borderLeft: 1,
          borderColor: 'divider',
          boxSizing: 'border-box',
          zIndex: theme.zIndex.drawer,
        }}
      />

      <Box
        component="main"
        data-tour-page
        sx={{
          flexGrow: 1,
          px: '20px',
          py: '18px',
          minHeight: `calc(100vh - ${toolbarHeight}px)`,
          // Pages that fill the window size themselves with it: calc(100vh - var(--toolbar-height)).
          '--toolbar-height': `${toolbarHeight}px`,
          boxSizing: 'border-box',
          bgcolor: 'background.paper',
          width: { sm: contentWidth },
          ml: { sm: `${contentLeft}px` },
          mt: { xs: listWidth || inspectorWidth ? 0 : `${toolbarHeight}px`, sm: `${toolbarHeight}px` },
        }}
      >
        <PageChromeContext.Provider value={chrome}>
          <ToolbarSlotContext.Provider value={toolbarSlot}>{children}</ToolbarSlotContext.Provider>
        </PageChromeContext.Provider>
      </Box>
      {!touring && <FloatingAssistant title={heading?.title || title} right={inspectorOuter} />}
      <ProductTour sidebarWidth={isMobile ? 0 : sidebarWidth} />
      <GuidedProject sidebarWidth={isMobile ? 0 : sidebarWidth} />
    </>
  );
};

export default Navigation;
