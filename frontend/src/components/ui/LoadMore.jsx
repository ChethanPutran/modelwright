// The end of a long list that is shown a page at a time: a "Load more" button that also fires by itself when it
// scrolls into view, so a list keeps filling as you read down it. `busy` stops it while a page is on its way.
import { useEffect, useRef } from 'react';
import { Box, Button } from '@mui/material';

export default function LoadMore({ onMore, busy = false, label = 'Load more' }) {
  const ref = useRef(null);
  useEffect(() => {
    const el = ref.current;
    if (!el || busy || typeof IntersectionObserver === 'undefined') return undefined;
    const watcher = new IntersectionObserver(([entry]) => { if (entry.isIntersecting) onMore(); }, { rootMargin: '120px' });
    watcher.observe(el);
    return () => watcher.disconnect();
  }, [onMore, busy]);
  return (
    <Box ref={ref} sx={{ display: 'flex', justifyContent: 'center', py: 1 }}>
      <Button size="small" variant="text" onClick={onMore} disabled={busy} sx={{ fontSize: 12 }}>{busy ? 'Loading…' : label}</Button>
    </Box>
  );
}
