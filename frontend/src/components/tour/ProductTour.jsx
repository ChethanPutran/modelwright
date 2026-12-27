// The product tour: a welcome screen, one tooltip per step and a completion screen. It starts by itself until the user
// finishes or skips it once (`tour_completed` of GET /onboarding, kept per user on the server); the Help menu starts
// it again. The shell renders it once.
import { useEffect } from 'react';
import { Button, Dialog, DialogActions, DialogContent, DialogContentText, DialogTitle } from '@mui/material';
import { useNavigate } from 'react-router-dom';
import { getChecklist } from '../../pages/Onboarding/api';
import { completeTour, startTour } from './startTour.js';
import TourStep from './TourStep.jsx';
import { currentStep, useTourStore } from './tourStore.js';

const saveCompletion = () => completeTour().catch((error) => {
  // The tour then starts by itself again on the next load; nothing the user has to act on now.
  console.warn('Could not save that the tour was completed', error);
});

function TourScreen({ screen, onDismiss, children }) {
  return (
    <Dialog open maxWidth="xs" fullWidth aria-labelledby="tour-screen-title" aria-describedby="tour-screen-text"
      onClose={(_, reason) => reason === 'escapeKeyDown' && onDismiss()}>
      <DialogTitle id="tour-screen-title">{screen.title}</DialogTitle>
      <DialogContent><DialogContentText id="tour-screen-text">{screen.text}</DialogContentText></DialogContent>
      <DialogActions>{children}</DialogActions>
    </Dialog>
  );
}

export default function ProductTour() {
  const navigate = useNavigate();
  const { phase, tour, steps, index, projectOpen, next, previous, skipSection, close } = useTourStore();
  const step = useTourStore(currentStep);

  useEffect(() => {
    let cancelled = false;
    getChecklist()
      .then((checklist) => (cancelled || checklist?.tour_completed !== false ? null : startTour()))
      .catch((error) => console.warn('Could not check whether to start the tour', error));
    return () => { cancelled = true; };
  }, []);

  // Reaching the completion screen counts, also when the page is closed from there.
  useEffect(() => {
    if (phase === 'finish') saveCompletion();
  }, [phase]);

  const skip = () => { saveCompletion(); close(); };

  if (phase === 'welcome') {
    return (
      <TourScreen screen={tour.welcome} onDismiss={skip}>
        <Button onClick={skip}>Skip tour</Button>
        <Button variant="contained" onClick={next} autoFocus>Start tour</Button>
      </TourScreen>
    );
  }
  if (step) {
    return (
      <TourStep step={step} index={index} total={steps.length}
        onNext={next} onPrevious={previous} onSkipSection={skipSection} onSkip={skip} />
    );
  }
  if (phase === 'finish') {
    return (
      <TourScreen screen={projectOpen ? tour.finish : tour.finish_without_project} onDismiss={close}>
        {!projectOpen && <Button onClick={() => { close(); navigate('/projects?new=1'); }}>Create a project</Button>}
        <Button variant="contained" onClick={close} autoFocus>Done</Button>
      </TourScreen>
    );
  }
  return null;
}
