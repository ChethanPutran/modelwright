// Where the controls named by a step's instructions are on the open page: one rectangle, or null, per instruction. Looked
// up repeatedly, because a page loads its data after it opens.
import { useEffect, useState } from 'react';
import { findControl } from './findControl.js';

const LOOKUP_MS = 200;
const NONE = [];

const rectOf = (el) => {
  const { top, left, width, height } = el.getBoundingClientRect();
  return { top, left, width, height };
};

export function useControlRects(how) {
  const [found, setFound] = useState({ how: null, rects: NONE, key: '' });
  useEffect(() => {
    const look = () => {
      const pages = document.querySelectorAll('[data-tour-page]');
      const rects = (how || NONE).map((h) => {
        const el = findControl(h.controls, pages);
        return el && rectOf(el);
      });
      const key = JSON.stringify(rects);
      setFound((prev) => (prev.how === how && prev.key === key ? prev : { how, rects, key }));
    };
    const timer = setInterval(look, LOOKUP_MS);
    return () => clearInterval(timer);
  }, [how]);
  return found.how === how ? found.rects : NONE; // never the previous step's
}
