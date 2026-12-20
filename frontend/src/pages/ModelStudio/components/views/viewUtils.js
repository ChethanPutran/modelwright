// Small helpers shared by the Model Studio sub-screens.
import { useEffect, useState } from 'react';

// Planned-action text and error messages come from the shared helper (utils/plannedAction.js).
export { errorText, PLANNED_ACTION_TEXT as PLANNED_NOTICE } from '../../../../utils/plannedAction';
import { errorText } from '../../../../utils/plannedAction';

/**
 * Load data with `fn` whenever `key` changes: `{data, error, loading}`. A null `key` loads nothing.
 * `fn` is read at that moment; `key` must capture everything it depends on.
 */
export function useLoad(fn, key) {
  const [state, setState] = useState({ key: undefined, data: null, error: null });
  useEffect(() => {
    if (key === null) return undefined;
    let alive = true;
    Promise.resolve()
      .then(fn)
      .then((data) => alive && setState({ key, data, error: null }))
      .catch((err) => alive && setState({ key, data: null, error: errorText(err) }));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  const current = state.key === key;
  return {
    data: current ? state.data : null,
    error: current ? state.error : null,
    loading: key !== null && !current,
    // `data` or an updater `(current) => next` (a live comment frame merges into the latest list).
    setData: (data) => setState((s) => ({ ...s, data: typeof data === 'function' ? data(s.data) : data })),
  };
}

export { formatCount } from '../../../../utils/format';

/** "[8, 197, 768]" */
export const shapeText = (shape) => (Array.isArray(shape) ? `[${shape.join(', ')}]` : String(shape ?? ''));

/** "2 errors", "1 warning" */
export const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
