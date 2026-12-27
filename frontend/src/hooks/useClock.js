// The current time in ms, moving once a second while `active` (a run is going, a panel says how long ago something was).
import { useEffect, useState } from 'react';

const TICK_MS = 1000;

export default function useClock(active) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return undefined;
    const timer = setInterval(() => setNow(Date.now()), TICK_MS);
    return () => clearInterval(timer);
  }, [active]);
  return now;
}
