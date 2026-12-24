// A long list read a page at a time: the first page loads (and refreshes) like any screen's data, and each call of
// `more.onMore` appends the next page. `loadPage(position)` answers `{ items, next }`: position is null for the first
// page, `next` is what to ask for the following one (null at the end). An item is listed once, whichever page brought it.
import { useCallback, useState } from 'react';
import { useApiData } from './useApiData';

export function usePagedList(loadPage, key, idOf) {
  const first = useApiData(() => loadPage(null), key);
  const [tail, setTail] = useState({ source: null, items: [], next: undefined });
  const [busy, setBusy] = useState(false);
  // Pages appended to an older first page are dropped when the first page is read again (a reload shows the true list).
  const current = tail.source === first.data ? tail : { source: first.data, items: [], next: undefined };
  const next = current.next === undefined ? first.data?.next ?? null : current.next;
  const firstItems = first.data?.items;
  const items = firstItems ? [...firstItems, ...current.items.filter((o) => !firstItems.some((f) => idOf(f) === idOf(o)))] : null;

  const onMore = useCallback(async () => {
    if (busy || next === null || next === undefined) return;
    setBusy(true);
    try {
      const page = await loadPage(next);
      setTail((prev) => {
        const base = prev.source === first.data ? prev : { source: first.data, items: [], next: undefined };
        return {
          source: first.data,
          items: [...base.items, ...page.items.filter((n) => !base.items.some((p) => idOf(p) === idOf(n)))],
          next: page.next,
        };
      });
    } finally {
      setBusy(false);
    }
  }, [busy, next, loadPage, first.data, idOf]);

  return { ...first, data: items, more: next !== null && next !== undefined ? { onMore, busy } : null };
}
