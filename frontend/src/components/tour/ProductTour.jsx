// The product tour: a welcome screen, one tooltip per step and a completion screen. It starts by itself until the user
// finishes or skips it once (`tour_completed` of GET /onboarding, kept per user on the server); the Help menu starts
// it again. Steps open the page they are about, without adding to the browser's history, and the tour ends on the page it
// started from. The shell renders it once.
import { useEffect, useRef } from 'react';
import { Box, Button, ButtonBase, Dialog, DialogActions, DialogContent, DialogContentText, DialogTitle, Typography } from '@mui/material';
import { useLocation, useNavigate } from 'react-router-dom';
import { getChecklist } from '../../pages/Onboarding/api';
import { PAGES, itemHref } from '../../navigation/sections.js';
import StoryPicture from '../guide/StoryPicture.jsx';
import { readProgress, useGuideStore } from '../guide/guideStore.js';
import { completeTour, startTour } from './startTour.js';
import TourStep from './TourStep.jsx';
import { currentStep, useTourStore } from './tourStore.js';

const saveCompletion = () => completeTour().catch((error) => {
  // The tour then starts by itself again on the next load; nothing the user has to act on now.
  console.warn('Could not save that the tour was completed', error);
});

const pageHref = (id) => {
  const page = PAGES.find((p) => p.id === id);
  return page ? itemHref(page) : null;
};

function TourScreen({ screen, onDismiss, guide, onGuide, children }) {
  return (
    <Dialog open maxWidth="xs" fullWidth aria-labelledby="tour-screen-title" aria-describedby="tour-screen-text"
      onClose={(_, reason) => reason === 'escapeKeyDown' && onDismiss()}>
      <DialogTitle id="tour-screen-title">{screen.title}</DialogTitle>
      <DialogContent>
        <DialogContentText id="tour-screen-text">{screen.text}</DialogContentText>
        <ButtonBase onClick={onGuide}
          sx={{ display: 'flex', width: '100%', mt: 2, textAlign: 'left', alignItems: 'stretch', borderRadius: '10px', overflow: 'hidden', border: 1, borderColor: 'divider', '&:hover, &:focus-visible': { borderColor: 'primary.main' } }}>
          <Box sx={{ width: 132, flexShrink: 0, display: 'flex', alignItems: 'center', bgcolor: '#080A1C' }}><StoryPicture name="transit" /></Box>
          <Box sx={{ p: '10px 14px' }}>
            <Typography sx={{ fontSize: 13, fontWeight: 600 }}>{`Or build something: ${guide.title}`}</Typography>
            <Typography sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 1.45 }}>{`${guide.description} Step by step, ${guide.estimate}.`}</Typography>
          </Box>
        </ButtonBase>
      </DialogContent>
      <DialogActions>{children}</DialogActions>
    </Dialog>
  );
}

export default function ProductTour({ sidebarWidth }) {
  const navigate = useNavigate();
  const location = useLocation();
  const origin = useRef(null); // the address the tour was started from
  const { phase, tour, steps, index, projectOpen, next, previous, skipSection, close } = useTourStore();
  const step = useTourStore(currentStep);

  useEffect(() => {
    let cancelled = false;
    getChecklist()
      .then((checklist) => (cancelled || checklist?.tour_completed !== false || readProgress() ? null : startTour()))
      .catch((error) => console.warn('Could not check whether to start the tour', error));
    return () => { cancelled = true; };
  }, []);

  // Reaching the completion screen counts, also when the page is closed from there.
  useEffect(() => {
    if (phase === 'finish') saveCompletion();
  }, [phase]);

  const href = pageHref(step?.page);
  useEffect(() => {
    if (href) navigate(href, { replace: true });
  }, [href, navigate]);

  // The steps are over (skipped or done): back to where they started.
  const touring = Boolean(step);
  useEffect(() => {
    if (touring || !origin.current) return;
    navigate(origin.current, { replace: true });
    origin.current = null;
  }, [touring, navigate]);

  const start = () => {
    origin.current = `${location.pathname}${location.search}`;
    next();
  };
  const skip = () => { saveCompletion(); close(); };
  const openStory = useGuideStore((s) => s.openStory);
  const buildInstead = () => { openStory(tour.guided_project); skip(); };

  if (phase === 'welcome') {
    return (
      <TourScreen screen={tour.welcome} onDismiss={skip} guide={tour.guided_project} onGuide={buildInstead}>
        <Button onClick={skip}>Skip tour</Button>
        <Button variant="contained" onClick={start} autoFocus>Start tour</Button>
      </TourScreen>
    );
  }
  if (step) {
    return (
      <TourStep step={step} index={index} total={steps.length} sidebarWidth={sidebarWidth}
        onNext={next} onPrevious={previous} onSkipSection={skipSection} onSkip={skip} />
    );
  }
  if (phase === 'finish') {
    return (
      <TourScreen screen={projectOpen ? tour.finish : tour.finish_without_project} onDismiss={close} guide={tour.guided_project} onGuide={buildInstead}>
        {!projectOpen && <Button onClick={() => { close(); navigate('/projects?new=1'); }}>Create a project</Button>}
        <Button variant="contained" onClick={close} autoFocus>Done</Button>
      </TourScreen>
    );
  }
  return null;
}
