// One step of the product tour, over the app, which cannot be clicked meanwhile. A step about a part of the shell dims
// everything but that part and puts the tooltip beside it. A step that shows a page (`showsPage`) keeps the page visible,
// highlights its sidebar row and marks the page's controls with the numbers of the instructions about them.
import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Box, Button, Modal, Paper, Popper, Typography } from '@mui/material';
import { ControlMark, HowTo } from './TourMarks.jsx';
import MoveHandle from './MoveHandle.jsx';
import { placeCard } from './placeCard.js';
import { useControlRects } from './useControlRects.js';
import { useMovable } from './useMovable.js';
import { useTargetRect } from './useTargetRect.js';

const SPOTLIGHT_MARGIN = 4;
const CARD_WIDTH = 360;
const DIM = 'rgba(0,0,0,0.5)';

// Beside a sidebar section, under a toolbar button; Popper picks another side when there is no room.
const POPPER_MODIFIERS = [
  { name: 'offset', options: { offset: [0, 14] } },
  { name: 'computeStyles', options: { gpuAcceleration: false } }, // no transform: a box the user moved is fixed to the window
  { name: 'flip', options: { fallbackPlacements: ['bottom', 'top', 'left'] } },
  { name: 'preventOverflow', options: { padding: 12, altAxis: true, tether: false } }, // on screen even if the element is not
];

// An element that is not on this screen: the tooltip goes to the middle of the window.
const middle = () => ({ top: window.innerHeight / 2, left: window.innerWidth / 2, width: 0, height: 0 });

function Spotlight({ rect }) {
  return (
    <Box
      aria-hidden
      sx={{
        position: 'fixed', borderRadius: '9px', pointerEvents: 'none', boxSizing: 'border-box',
        boxShadow: (t) => `0 0 0 2px ${t.palette.primary.main}, 0 0 0 200vmax ${DIM}`,
        transition: 'top 180ms ease, left 180ms ease, width 180ms ease, height 180ms ease',
        '@media (prefers-reduced-motion: reduce)': { transition: 'none' },
      }}
      style={{
        top: rect.top - SPOTLIGHT_MARGIN,
        left: rect.left - SPOTLIGHT_MARGIN,
        width: rect.width + 2 * SPOTLIGHT_MARGIN,
        height: rect.height + 2 * SPOTLIGHT_MARGIN,
      }}
    />
  );
}

function StepCard({ ref, step, index, total, marked, sx, style, handle, onNext, onPrevious, onSkipSection, onSkip }) {
  const last = index === total - 1;
  return (
    <Paper
      ref={ref}
      role="dialog"
      aria-labelledby="tour-step-title"
      aria-describedby="tour-step-text"
      elevation={8}
      style={style}
      sx={{ width: CARD_WIDTH, maxWidth: 'calc(100vw - 24px)', maxHeight: 'calc(100dvh - 24px)', display: 'flex', flexDirection: 'column', boxSizing: 'border-box', p: '14px 16px', borderRadius: '12px', border: 1, borderColor: 'divider', ...sx }}
    >
      <MoveHandle handle={handle}>{[step.section !== step.title && step.section, `${index + 1} of ${total}`].filter(Boolean).join(' · ')}</MoveHandle>
      <Box aria-live="polite" sx={{ minHeight: 0, overflowY: 'auto' }}>
        <Typography id="tour-step-title" component="h2" sx={{ fontSize: 14, fontWeight: 600, mt: '2px' }}>{step.title}</Typography>
        <Typography id="tour-step-text" sx={{ fontSize: 13, color: 'text.secondary', lineHeight: 1.5, mt: '4px' }}>{step.text}</Typography>
        {step.how?.length > 0 && <HowTo how={step.how} marked={marked} />}
      </Box>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mt: '14px' }}>
        <Button onClick={onSkip} sx={{ whiteSpace: 'nowrap', px: '6px', ml: '-6px' }}>Skip tour</Button>
        {step.section && <Button onClick={onSkipSection} sx={{ whiteSpace: 'nowrap', px: '6px' }}>Skip section</Button>}
        <Box sx={{ flexGrow: 1 }} />
        <Button variant="outlined" onClick={onPrevious} disabled={index === 0}>Previous</Button>
        <Button variant="contained" onClick={onNext} autoFocus>{last ? 'Finish' : 'Next'}</Button>
      </Box>
    </Paper>
  );
}

// A step about a part of the shell.
function ShellStep({ card, movedTo, ...props }) {
  const rect = useTargetRect(props.step.target);
  const anchor = useMemo(() => {
    const { top, left, width, height } = rect || middle();
    return { getBoundingClientRect: () => new DOMRect(left, top, width, height) };
  }, [rect]);
  return (
    <>
      {rect && <Spotlight rect={rect} />}
      {rect === null && <Box aria-hidden sx={{ position: 'fixed', inset: 0, bgcolor: DIM }} />}
      {rect !== undefined && (
        <Popper open disablePortal anchorEl={anchor} placement="right" modifiers={POPPER_MODIFIERS} popperOptions={{ strategy: 'fixed' }}>
          <StepCard {...props} ref={card} marked={[]} style={movedTo || undefined} />
        </Popper>
      )}
    </>
  );
}

// A step about the page that is open. On a phone the sidebar is closed, so there is no row to highlight.
function PageStep({ sidebarWidth, card, movedTo, ...props }) {
  const row = useTargetRect(props.step.target);
  const controls = useControlRects(props.step.how);
  const [position, setPosition] = useState(null);
  const pageLeft = row ? sidebarWidth : 0;

  useLayoutEffect(() => {
    const place = () => {
      const { offsetWidth: width, offsetHeight: height } = card.current;
      const area = { left: pageLeft, top: 0, width: window.innerWidth - pageLeft, height: window.innerHeight };
      const next = placeCard({ width, height }, area, controls.filter(Boolean));
      setPosition((prev) => (prev?.left === next.left && prev?.top === next.top ? prev : next));
    };
    place();
    window.addEventListener('resize', place);
    return () => window.removeEventListener('resize', place);
  }, [props.step, controls, pageLeft, card]);

  return (
    <>
      {row && (
        // Clips the spotlight's shadow, so that only the sidebar is dimmed.
        <Box aria-hidden sx={{ position: 'fixed', top: 0, bottom: 0, left: 0, clipPath: 'inset(0)' }} style={{ width: sidebarWidth }}>
          <Spotlight rect={row} />
        </Box>
      )}
      {controls.map((rect, i) => rect && <ControlMark key={props.step.how[i].text} n={i + 1} rect={rect} />)}
      <StepCard {...props} ref={card} marked={controls.map(Boolean)} sx={{ position: 'fixed' }}
        style={movedTo || position || { left: 0, top: 0, visibility: 'hidden' }} />
    </>
  );
}

export default function TourStep({ sidebarWidth, ...props }) {
  const { step, onNext, onPrevious, onSkip } = props;
  const card = useRef(null);
  const { style: movedTo, handle } = useMovable(card, step);
  const box = { ...props, card, movedTo, handle };
  const onKeyDown = (event) => {
    if (event.key === 'ArrowRight') onNext();
    else if (event.key === 'ArrowLeft') onPrevious();
  };
  return (
    <Modal open hideBackdrop onClose={(_, reason) => reason === 'escapeKeyDown' && onSkip()}>
      <Box tabIndex={-1} onKeyDown={onKeyDown} sx={{ outline: 'none' }}>
        {step.showsPage ? <PageStep {...box} sidebarWidth={sidebarWidth} /> : <ShellStep {...box} />}
      </Box>
    </Modal>
  );
}
