// Where the element marked data-tour="<target>" is on screen, followed while it moves (the sidebar opens, the window
// is resized, a list loads). undefined: not looked for yet; null: not on this screen.
import { useEffect, useState } from 'react';

// How long an element may take to appear, e.g. while the sidebar opens.
const APPEAR_MS = 500;

// The sidebar is rendered twice (phone drawer and desktop pane), so take the copy that is displayed.
const findVisible = (target) => [...document.querySelectorAll(`[data-tour="${target}"]`)]
  .find((el) => el.getClientRects().length > 0);

const sameRect = (a, b) => Boolean(a && b)
  && a.top === b.top && a.left === b.left && a.width === b.width && a.height === b.height;

export function useTargetRect(target) {
  const [rect, setRect] = useState(undefined);
  useEffect(() => {
    const started = performance.now();
    let frame = 0;
    let scrolled = false;
    const follow = () => {
      const el = findVisible(target);
      if (el) {
        if (!scrolled) {
          el.scrollIntoView({ block: 'nearest' });
          scrolled = true;
        }
        const { top, left, width, height } = el.getBoundingClientRect();
        const next = { top, left, width, height };
        setRect((prev) => (sameRect(prev, next) ? prev : next));
      } else if (performance.now() - started > APPEAR_MS) {
        setRect(null);
      }
      frame = requestAnimationFrame(follow);
    };
    frame = requestAnimationFrame(follow);
    return () => cancelAnimationFrame(frame);
  }, [target]);
  return rect;
}
