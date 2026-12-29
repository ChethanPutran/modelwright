// Lets the user move the box of a tour or guide step, by dragging its handle (MoveHandle.jsx) or with the arrow keys. It
// stays where it is put until the step changes; the next step is placed beside its own controls again.
import { useEffect, useRef, useState } from 'react';
import { keepOnScreen } from './placeCard.js';

const KEY_STEP = 24;
const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
const place = (box, left, top) => keepOnScreen({ left, top }, { width: box.offsetWidth, height: box.offsetHeight },
  { width: window.innerWidth, height: window.innerHeight });

/**
 * `card` is the box's ref, `step` what it is about now. Returns `style`, which overrides the box's own place once it was
 * moved (null until then), and `handle`, the props of its MoveHandle.
 */
export function useMovable(card, step) {
  const [moved, setMoved] = useState(null); // { step, left, top }
  const grip = useRef(null); // where in the box the pointer took hold
  const at = moved?.step === step ? moved : null;
  const isMoved = Boolean(at);

  // A box that grows, or a window that shrinks, must not push its buttons off the screen.
  useEffect(() => {
    const box = card.current;
    if (!isMoved || !box) return undefined;
    const keep = () => setMoved((prev) => {
      if (!prev) return prev;
      const next = place(box, prev.left, prev.top);
      return next.left === prev.left && next.top === prev.top ? prev : { ...prev, ...next };
    });
    const observer = new ResizeObserver(keep);
    observer.observe(box);
    window.addEventListener('resize', keep);
    return () => { observer.disconnect(); window.removeEventListener('resize', keep); };
  }, [card, isMoved]);

  const release = () => { grip.current = null; };
  const handle = {
    onPointerDown: (e) => {
      if (e.button !== 0) return;
      const { left, top } = card.current.getBoundingClientRect();
      grip.current = { x: e.clientX - left, y: e.clientY - top };
      e.currentTarget.setPointerCapture(e.pointerId);
    },
    onPointerMove: (e) => {
      if (grip.current) setMoved({ step, ...place(card.current, e.clientX - grip.current.x, e.clientY - grip.current.y) });
    },
    onPointerUp: release,
    onPointerCancel: release,
    onKeyDown: (e) => {
      const by = ARROWS[e.key];
      if (!by) return;
      e.preventDefault();
      e.stopPropagation(); // in the tour the arrow keys also go to the next and previous step
      const { left, top } = card.current.getBoundingClientRect();
      setMoved({ step, ...place(card.current, left + by[0] * KEY_STEP, top + by[1] * KEY_STEP) });
    },
  };
  return { style: at && { position: 'fixed', left: at.left, top: at.top }, handle };
}
