// Calls `refresh` now and then while a screen is mounted: every `fastMs` while something is live (`busy`), every
// `idleMs` when nothing is, and not at all while the browser tab is hidden (it refreshes as soon as the tab is shown
// again). The next call waits for the last one to finish, so a slow backend is never asked twice at once.
import { useEffect, useRef } from 'react';

export default function usePolling(refresh, { busy, fastMs, idleMs }) {
  const refreshRef = useRef(refresh);
  const busyRef = useRef(busy);
  useEffect(() => {
    refreshRef.current = refresh;
    busyRef.current = busy;
  });

  useEffect(() => {
    let timer = null;
    let stopped = false;
    const schedule = () => {
      if (!stopped) timer = setTimeout(tick, busyRef.current ? fastMs : idleMs);
    };
    async function tick() {
      if (!document.hidden) await refreshRef.current();
      schedule();
    }
    const onVisible = () => {
      if (document.hidden) return;
      clearTimeout(timer);
      tick();
    };
    document.addEventListener('visibilitychange', onVisible);
    timer = setTimeout(tick, 0);
    return () => {
      stopped = true;
      clearTimeout(timer);
      document.removeEventListener('visibilitychange', onVisible);
    };
  }, [fastMs, idleMs]);
}
