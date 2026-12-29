// The sidebar footer's Help button: start the product tour again, start or continue a guided
// project, or open the getting-started checklist.
import { useState } from 'react';
import { Alert, IconButton, ListItemIcon, ListItemText, Menu, MenuItem, Snackbar, Tooltip } from '@mui/material';
import { ConstructionOutlined, FlagOutlined, HelpOutlineOutlined, PlayArrowOutlined, TourOutlined } from '@mui/icons-material';
import { useNavigate } from 'react-router-dom';
import { readProgress } from './guide/guideStore.js';
import { chooseGuide, continueGuide } from './guide/startGuide.js';
import { startTour } from './tour/startTour.js';
import { errorText } from '../utils/plannedAction';

export default function HelpMenu({ onNavigate, buttonSx }) {
  const navigate = useNavigate();
  const [anchor, setAnchor] = useState(null);
  const [error, setError] = useState(null);
  const pick = (action) => () => { setAnchor(null); onNavigate?.(); action(); };

  return (
    <>
      <Tooltip title="Help" placement="top">
        <IconButton data-tour="help" aria-label="Help" aria-haspopup="menu" onClick={(e) => setAnchor(e.currentTarget)} sx={buttonSx}>
          <HelpOutlineOutlined fontSize="small" />
        </IconButton>
      </Tooltip>
      <Menu anchorEl={anchor} open={Boolean(anchor)} onClose={() => setAnchor(null)}
        anchorOrigin={{ vertical: 'top', horizontal: 'left' }} transformOrigin={{ vertical: 'bottom', horizontal: 'left' }}>
        <MenuItem onClick={pick(() => startTour().catch((err) => setError(errorText(err))))}>
          <ListItemIcon><TourOutlined fontSize="small" /></ListItemIcon>
          <ListItemText primary="Take the tour" />
        </MenuItem>
        {anchor && readProgress() && (
          <MenuItem onClick={pick(() => continueGuide().catch((err) => setError(errorText(err))))}>
            <ListItemIcon><PlayArrowOutlined fontSize="small" /></ListItemIcon>
            <ListItemText primary="Continue the guided project" />
          </MenuItem>
        )}
        <MenuItem onClick={pick(() => chooseGuide().catch((err) => setError(errorText(err))))}>
          <ListItemIcon><ConstructionOutlined fontSize="small" /></ListItemIcon>
          <ListItemText primary="Build a project step by step" />
        </MenuItem>
        <MenuItem onClick={pick(() => navigate('/welcome'))}>
          <ListItemIcon><FlagOutlined fontSize="small" /></ListItemIcon>
          <ListItemText primary="Getting started" />
        </MenuItem>
      </Menu>
      <Snackbar open={Boolean(error)} autoHideDuration={6000} onClose={() => setError(null)}>
        <Alert severity="error" onClose={() => setError(null)}>{error}</Alert>
      </Snackbar>
    </>
  );
}
