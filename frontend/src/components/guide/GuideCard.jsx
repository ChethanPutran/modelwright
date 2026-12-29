// The card of a guided step. The app stays usable around it: the user presses the app's own buttons, which are marked with
// the numbers of the instructions about them, and Next opens up once the step is done.
import { useLayoutEffect, useRef, useState } from 'react';
import { Alert, Box, Button, LinearProgress, Paper, Typography } from '@mui/material';
import { CheckCircle } from '@mui/icons-material';
import { useLocation, useNavigate } from 'react-router-dom';
import { ControlMark, HowTo } from '../tour/TourMarks.jsx';
import MoveHandle from '../tour/MoveHandle.jsx';
import { placeCard } from '../tour/placeCard.js';
import { useControlRects } from '../tour/useControlRects.js';
import { useMovable } from '../tour/useMovable.js';
import { errorText } from '../../utils/plannedAction';
import CodeBlock from '../ui/CodeBlock.jsx';
import { openStageForm, runAction } from './guideActions.js';
import { afterChapter, isAtStep, stepHref } from './guideSteps.js';
import { useStepState } from './useStepState.js';

const CARD_WIDTH = 340;
const IF_FAILED = 'The run did not finish. Open it to see why, then run the pipeline again from the canvas.';
const IDLE = { step: null, busy: false, notice: null };

export default function GuideCard({ guide, step, index, progress, sidebarWidth, onGoTo, onLeave }) {
  const navigate = useNavigate();
  const location = useLocation();
  const href = stepHref(step, progress);
  const onPage = isAtStep(step, progress, location);
  const { done, failed } = useStepState(step);
  const waiting = Boolean(step.done_when) && !done;
  const controls = useControlRects(step.how);
  const marked = controls.map((rect) => Boolean(rect) && onPage);
  const card = useRef(null);
  const [position, setPosition] = useState(null);
  const { style: movedTo, handle } = useMovable(card, step);

  // The step's button; what it said belongs to its step only.
  const [action, setAction] = useState(IDLE);
  const { busy, notice } = action.step === step ? action : IDLE;
  const act = async (run) => {
    setAction({ step, busy: true, notice: null });
    try {
      const text = await run(step, { guide, progress, navigate, href, onPage });
      setAction({ step, busy: false, notice: text ? { severity: 'success', text } : null });
    } catch (error) {
      setAction({ step, busy: false, notice: { severity: 'error', text: errorText(error) } });
    }
  };

  useLayoutEffect(() => {
    const place = () => {
      const { offsetWidth: width, offsetHeight: height } = card.current;
      const left = window.innerWidth > sidebarWidth + CARD_WIDTH ? sidebarWidth : 0;
      const area = { left, top: 0, width: window.innerWidth - left, height: window.innerHeight };
      const next = placeCard({ width, height }, area, controls.filter(Boolean), 'left');
      setPosition((prev) => (prev?.left === next.left && prev?.top === next.top ? prev : next));
    };
    place();
    window.addEventListener('resize', place);
    return () => window.removeEventListener('resize', place);
  }, [step, controls, sidebarWidth, waiting, failed, onPage, notice]);

  return (
    <>
      {(waiting || !step.done_when) && controls.map((rect, i) => rect && onPage && <ControlMark key={step.how[i].text} n={i + 1} rect={rect} />)}
      <Paper
        ref={card}
        role="region"
        aria-label={`Guide: ${guide.title}`}
        elevation={8}
        style={movedTo || position || { left: 0, top: 0, visibility: 'hidden' }}
        sx={{
          position: 'fixed', zIndex: (t) => t.zIndex.drawer + 3, width: CARD_WIDTH, maxWidth: 'calc(100vw - 24px)', maxHeight: 'calc(100dvh - 24px)',
          display: 'flex', flexDirection: 'column', boxSizing: 'border-box', overflow: 'hidden', borderRadius: '12px', border: 1, borderColor: 'primary.main',
        }}
      >
        <LinearProgress variant="determinate" value={(100 * (index + (waiting ? 0 : 1))) / guide.steps.length} aria-label="Progress of the guide" />
        <MoveHandle handle={handle} sx={{ p: '10px 16px 0' }}>{[step.chapter || guide.title, `step ${index + 1} of ${guide.steps.length}`].join(' · ')}</MoveHandle>
        <Box sx={{ p: '0 16px', minHeight: 0, overflowY: 'auto' }} aria-live="polite">
          <Typography component="h2" sx={{ fontSize: 14, fontWeight: 600, mt: '2px' }}>{step.title}</Typography>
          <Typography sx={{ fontSize: 13, color: 'text.secondary', lineHeight: 1.5, mt: '4px' }}>{step.text}</Typography>
          <HowTo how={step.how} marked={marked} />
          {failed && <Alert severity="error" sx={{ mt: '10px', fontSize: 12 }}>{step.if_failed || IF_FAILED}</Alert>}
          {step.done_when && done && (
            <Box sx={{ display: 'flex', alignItems: 'center', gap: '6px', mt: '10px', fontSize: 13, fontWeight: 600, color: 'success.main' }}>
              <CheckCircle sx={{ fontSize: 18 }} />
              Done! On to the next step.
            </Box>
          )}
          {!onPage && <Button size="small" variant="outlined" onClick={() => navigate(href)} sx={{ mt: '10px' }}>Take me there</Button>}
          {step.snippet && <CodeBlock title="Request" code={step.snippet} language="json" maxHeight={72} sx={{ mt: '10px' }} />}
          {step.action && waiting && onPage && (
            <Button size="small" variant="contained" disabled={busy} onClick={() => act(runAction)} sx={{ mt: '10px' }}>{step.action_label}</Button>
          )}
          {notice && <Alert severity={notice.severity} sx={{ mt: '10px', fontSize: 12 }}>{notice.text}</Alert>}
          {step.stage && waiting && onPage && (
            <Button size="small" variant="contained" disabled={busy} onClick={() => act(openStageForm)} sx={{ mt: '10px' }}>{step.stage_label}</Button>
          )}
        </Box>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, p: '14px 16px' }}>
          <Button onClick={onLeave} sx={{ px: '6px', ml: '-6px' }} title="Continue any time from the Help menu">Leave</Button>
          <Box sx={{ flexGrow: 1 }} />
          {step.optional && waiting && <Button onClick={() => onGoTo(afterChapter(guide.steps, index))} sx={{ whiteSpace: 'nowrap', px: 1 }}>Skip this part</Button>}
          <Button variant="outlined" disabled={index === 0} onClick={() => onGoTo(index - 1)}>Previous</Button>
          <Button variant={waiting ? 'outlined' : 'contained'} disabled={waiting} onClick={() => onGoTo(index + 1)}>
            {index === guide.steps.length - 1 ? 'Finish' : 'Next'}
          </Button>
        </Box>
      </Paper>
    </>
  );
}
