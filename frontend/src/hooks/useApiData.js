// Load data for a screen: `load` is a memoised function (useCallback) that returns a promise, or null to load nothing.
// The data is kept per `load`, so changing its dependencies reloads; `reload()` fetches again with the same function.
// With a `key` (a string naming the request), `load` may be an inline function: the key, not the function, says
// when to fetch again. Errors become readable text.
// A request that was loaded before (in this project) draws its last answer at once and is fetched again behind it, so
// going back to a screen never waits: `loading` stays false for that quiet refresh and `refreshing` is true. The
// answer replaces the old one only when it arrives.
import { useCallback, useEffect, useRef, useState } from 'react';
import { errorText } from '../utils/plannedAction';
import { cachedData, rememberData } from '../services/apiDataCache';

export { errorText };

export function useApiData(load, key) {
  const id = key === undefined ? load : key;
  const loadRef = useRef(load);
  const [tick, setTick] = useState(0);
  const [state, setState] = useState({ id: null, tick: -1, data: null, error: null });

  useEffect(() => {
    loadRef.current = load;
  });

  useEffect(() => {
    if (!id) return undefined;
    let cancelled = false;
    Promise.resolve()
      .then(() => loadRef.current())
      .then((data) => {
        if (cancelled) return;
        rememberData(id, data);
        setState({ id, tick, data, error: null });
      })
      .catch((err) => { if (!cancelled) setState({ id, tick, data: null, error: errorText(err) }); });
    return () => { cancelled = true; };
  }, [id, tick]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  const current = state.id === id;
  // Not loaded yet in this mount: what an earlier visit loaded, if anything.
  const remembered = current ? undefined : cachedData(id);
  const quiet = remembered !== undefined;
  return {
    // Keep showing the previous data while a reload of the same request is on its way.
    data: current ? state.data : quiet ? remembered : null,
    error: current ? state.error : null,
    loading: Boolean(id) && !quiet && (!current || state.tick !== tick),
    refreshing: Boolean(id) && (quiet || (current && state.tick !== tick)),
    reload,
  };
}

export default useApiData;
