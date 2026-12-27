// One step of the product tour: the page dimmed except for the highlighted element, and a tooltip beside it with
// Previous, Next, Skip section (inside a section) and Skip tour. A feature's tooltip also says how to use it. While it is shown the page behind cannot be clicked.
import { useMemo } from 'react';
import { Box, Button, Modal, Paper, Popper, Typography } from '@mui/material';
import { useTargetRect } from './useTargetRect.js';

const SPOTLIGHT_MARGIN = 4;
const CARD_WIDTH = 360;

// Beside a sidebar section, under a toolbar button; Popper picks another side when there is no room.
const POPPER_MODIFIERS = [
  { name: 'offset', options: { offset: [0, 14] } },
  { name: 'flip', options: { fallbackPlacements: ['bottom', 'top', 'left'] } },
  { name: 'preventOverflow', options: { padding: 12, altAxis: true } },
];

// An element that is not on this screen: the tooltip goes to the middle of the window.
const middle = () => ({ top: window.innerHeight / 2, left: window.innerWidth / 2, width: 0, height: 0 });

function Spotlight({ rect }) {
  return (
    <Box
      aria-hidden
      sx={{
        position: 'fixed', borderRadius: '9px', pointerEvents: 'none', boxSizing: 'border-box',
        boxShadow: (t) => `0 0 0 2px ${t.palette.primary.main}, 0 0 0 200vmax rgba(0,0,0,0.5)`,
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

function HowTo({ how }) {
  return (
    <Box component="ol" sx={{ m: 0, mt: '10px', pl: '20px', fontSize: 13, lineHeight: 1.5, '& li + li': { mt: '4px' }, '& li::marker': { color: 'primary.main', fontWeight: 600 } }}>
      {how.map((line) => <li key={line}>{line}</li>)}
    </Box>
  );
}

export default function TourStep({ step, index, total, onNext, onPrevious, onSkipSection, onSkip }) {
  const rect = useTargetRect(step.target);
  const anchor = useMemo(() => {
    const { top, left, width, height } = rect || middle();
    return { getBoundingClientRect: () => new DOMRect(left, top, width, height) };
  }, [rect]);
  const last = index === total - 1;

  const onKeyDown = (event) => {
    if (event.key === 'ArrowRight') onNext();
    else if (event.key === 'ArrowLeft') onPrevious();
  };

  return (
    <Modal open hideBackdrop onClose={(_, reason) => reason === 'escapeKeyDown' && onSkip()}>
      <Box tabIndex={-1} onKeyDown={onKeyDown} sx={{ outline: 'none' }}>
        {rect && <Spotlight rect={rect} />}
        {rect === null && <Box aria-hidden sx={{ position: 'fixed', inset: 0, bgcolor: 'rgba(0,0,0,0.5)' }} />}
        {rect !== undefined && (
          <Popper open disablePortal anchorEl={anchor} placement="right" modifiers={POPPER_MODIFIERS} popperOptions={{ strategy: 'fixed' }}>
            <Paper
              role="dialog"
              aria-labelledby="tour-step-title"
              aria-describedby="tour-step-text"
              elevation={8}
              sx={{ width: CARD_WIDTH, maxWidth: 'calc(100vw - 24px)', maxHeight: 'calc(100vh - 24px)', display: 'flex', flexDirection: 'column', boxSizing: 'border-box', p: '14px 16px', borderRadius: '12px', border: 1, borderColor: 'divider' }}
            >
              <Box aria-live="polite" sx={{ minHeight: 0, overflowY: 'auto' }}>
                <Typography variant="caption" color="text.secondary">{[step.section !== step.title && step.section, `${index + 1} of ${total}`].filter(Boolean).join(' · ')}</Typography>
                <Typography id="tour-step-title" component="h2" sx={{ fontSize: 14, fontWeight: 600, mt: '2px' }}>{step.title}</Typography>
                <Typography id="tour-step-text" sx={{ fontSize: 13, color: 'text.secondary', lineHeight: 1.5, mt: '4px' }}>{step.text}</Typography>
                {step.how?.length > 0 && <HowTo how={step.how} />}
              </Box>
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mt: '14px' }}>
                <Button onClick={onSkip} sx={{ whiteSpace: 'nowrap', px: '6px', ml: '-6px' }}>Skip tour</Button>
                {step.section && <Button onClick={onSkipSection} sx={{ whiteSpace: 'nowrap', px: '6px' }}>Skip section</Button>}
                <Box sx={{ flexGrow: 1 }} />
                <Button variant="outlined" onClick={onPrevious} disabled={index === 0}>Previous</Button>
                <Button variant="contained" onClick={onNext} autoFocus>{last ? 'Finish' : 'Next'}</Button>
              </Box>
            </Paper>
          </Popper>
        )}
      </Box>
    </Modal>
  );
}
