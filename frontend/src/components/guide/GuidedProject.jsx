// The guided project: the choice of one, the story of its problem, the project it creates, and the steps the user then does in the app. The
// shell renders it once. A started guide continues by itself after a reload, in its project, until the user leaves it.
import { useEffect, useState } from 'react';
import { Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogContentText, DialogTitle, MobileStepper } from '@mui/material';
import { useNavigate } from 'react-router-dom';
import { getProjectId, isProjectChosen, openProject } from '../../services/project.js';
import { errorText } from '../../utils/plannedAction';
import { getTour } from '../tour/startTour.js';
import GuideCard from './GuideCard.jsx';
import GuideOption from './GuideOption.jsx';
import StoryPicture from './StoryPicture.jsx';
import { stepHref } from './guideSteps.js';
import { readProgress, useGuideStore, writeProgress } from './guideStore.js';
import { startGuidedProject } from './startGuide.js';

function Choice({ guides, onPick, onClose }) {
  return (
    <Dialog open maxWidth="xs" fullWidth aria-labelledby="guide-choice-title" onClose={onClose}>
      <DialogTitle id="guide-choice-title">What do you want to build?</DialogTitle>
      <DialogContent sx={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
        {guides.map((g) => <GuideOption key={g.id} guide={g} onPick={() => onPick(g)} />)}
      </DialogContent>
      <DialogActions><Button onClick={onClose}>Not now</Button></DialogActions>
    </Dialog>
  );
}

function Story({ guide, index, onGoTo, onClose }) {
  const [state, setState] = useState({ busy: false, error: null });
  const page = guide.story[index];
  const last = index === guide.story.length - 1;

  const build = async () => {
    setState({ busy: true, error: null });
    try {
      const progress = await startGuidedProject(guide.id);
      writeProgress(progress);
      openProject(progress.projectId, stepHref(guide.steps[0], progress));
    } catch (error) {
      setState({ busy: false, error: errorText(error) });
    }
  };

  return (
    <Dialog open maxWidth="xs" fullWidth aria-labelledby="guide-story-title" aria-describedby="guide-story-text"
      onClose={(_, reason) => reason === 'escapeKeyDown' && !state.busy && onClose()}>
      <StoryPicture name={page.picture} />
      <DialogTitle id="guide-story-title">{page.title}</DialogTitle>
      <DialogContent sx={{ minHeight: 96 }}>
        <DialogContentText id="guide-story-text" aria-live="polite">{page.text}</DialogContentText>
        {state.error && <Alert severity="error" sx={{ mt: 2 }}>{state.error}</Alert>}
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose} disabled={state.busy}>Not now</Button>
        <MobileStepper variant="dots" position="static" steps={guide.story.length} activeStep={index}
          backButton={null} nextButton={null} sx={{ flexGrow: 1, justifyContent: 'center', bgcolor: 'transparent' }} />
        {index > 0 && <Button variant="outlined" onClick={() => onGoTo(index - 1)} disabled={state.busy}>Previous</Button>}
        {last
          ? <Button variant="contained" onClick={build} disabled={state.busy} autoFocus>{state.busy ? 'Preparing…' : 'Build it'}</Button>
          : <Button variant="contained" onClick={() => onGoTo(index + 1)} autoFocus>Next</Button>}
      </DialogActions>
    </Dialog>
  );
}

export default function GuidedProject({ sidebarWidth }) {
  const navigate = useNavigate();
  const { phase, guides, guide, index, progress, resume, openStory, goTo, leave } = useGuideStore();
  const step = phase === 'step' ? guide.steps[index] : null;

  useEffect(() => {
    const started = readProgress();
    if (!started || started.paused || !isProjectChosen() || started.projectId !== getProjectId()) return undefined;
    let cancelled = false;
    getTour()
      .then((tour) => {
        const found = tour.guided_projects.find((g) => g.id === started.guideId);
        if (found && !cancelled) resume(found, started);
      })
      .catch((error) => console.warn('Could not continue the guided project', error));
    return () => { cancelled = true; };
  }, [resume]);

  // Next and Previous open the page of the step they go to; otherwise the user moves around freely.
  const goToStep = (next) => {
    goTo(next);
    if (guide.steps[next]) navigate(stepHref(guide.steps[next], progress));
  };

  if (phase === 'choose') return <Choice guides={guides} onPick={openStory} onClose={leave} />;
  if (phase === 'story') return <Story guide={guide} index={index} onGoTo={goTo} onClose={leave} />;
  if (step) {
    return <GuideCard guide={guide} step={step} index={index} progress={progress} sidebarWidth={sidebarWidth} onGoTo={goToStep} onLeave={leave} />;
  }
  if (phase === 'finish') {
    return (
      <Dialog open maxWidth="xs" fullWidth aria-labelledby="guide-finish-title" aria-describedby="guide-finish-text" onClose={leave}>
        <Box aria-hidden><StoryPicture name={guide.picture} /></Box>
        <DialogTitle id="guide-finish-title">{guide.finish.title}</DialogTitle>
        <DialogContent><DialogContentText id="guide-finish-text">{guide.finish.text}</DialogContentText></DialogContent>
        <DialogActions><Button variant="contained" onClick={leave} autoFocus>Done</Button></DialogActions>
      </Dialog>
    );
  }
  return null;
}
