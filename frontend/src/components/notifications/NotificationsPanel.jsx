// The notifications popover: All / Mentions / Alerts filters with unread counts, today's and earlier notifications,
// mark one read by opening it, mark all as read.
import { useEffect, useState } from 'react';
import { Box, Divider, IconButton, LinearProgress, Link, Tooltip, Typography } from '@mui/material';
import DesignIcon from '../ui/DesignIcon.jsx';
import { useNavigate } from 'react-router-dom';
import SegmentedControl from '../ui/SegmentedControl.jsx';
import { objectPath } from '../../navigation/objectRoutes';
import { errorText, runAction } from '../../utils/plannedAction';
import { listNotifications, markAllRead, markRead } from './api';
import NotificationItem from './NotificationItem.jsx';

const isToday = (iso) => new Date(iso).toDateString() === new Date().toDateString();

export default function NotificationsPanel({ counts, onClose, onChanged, onSettings }) {
  const navigate = useNavigate();
  const [filter, setFilter] = useState('all');
  const [page, setPage] = useState({ items: [], next: null, loading: true, error: null });
  const [notice, setNotice] = useState(null);

  useEffect(() => {
    let cancelled = false;
    listNotifications(filter)
      .then((p) => { if (!cancelled) setPage({ items: p?.items || [], next: p?.next_cursor || null, loading: false, error: null }); })
      .catch((e) => { if (!cancelled) setPage({ items: [], next: null, loading: false, error: errorText(e) }); });
    return () => { cancelled = true; };
  }, [filter]);

  const more = async () => {
    try {
      const p = await listNotifications(filter, page.next);
      setPage((cur) => ({ ...cur, items: [...cur.items, ...(p?.items || [])], next: p?.next_cursor || null }));
    } catch (e) {
      setNotice({ severity: 'error', text: errorText(e) });
    }
  };

  const open = async (item) => {
    if (!item.read) {
      const outcome = await runAction(() => markRead(item.id));
      if (outcome.data) { setPage((cur) => ({ ...cur, items: cur.items.map((n) => (n.id === item.id ? outcome.data : n)) })); onChanged(); }
    }
    const path = objectPath(item.target);
    if (path) { onClose(); navigate(path); }
  };

  const readAll = async () => {
    const outcome = await runAction(() => markAllRead(filter));
    if (outcome.data) { setPage((cur) => ({ ...cur, items: cur.items.map((n) => ({ ...n, read: true })) })); onChanged(); setNotice(null); }
    else setNotice(outcome);
  };

  const groups = [
    { label: 'Today', items: page.items.filter((n) => isToday(n.created_at)) },
    { label: 'Earlier', items: page.items.filter((n) => !isToday(n.created_at)) },
  ].filter((g) => g.items.length);
  const withCount = (label, n) => (n ? `${label} ${n}` : label);

  return (
    <Box role="dialog" aria-label="Notifications" sx={{ width: 380, maxWidth: '100vw' }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, px: 1.75, pt: 1.5, pb: 1.25 }}>
        <Typography sx={{ fontSize: 14, fontWeight: 600, flexGrow: 1 }}>Notifications</Typography>
        <Link component="button" underline="none" sx={{ fontSize: 12, lineHeight: 'normal', color: 'primary.dark' }} onClick={readAll}>Mark all as read</Link>
        <Tooltip title="Notification settings">
          <IconButton size="small" aria-label="Notification settings" sx={{ width: 24, height: 24, color: 'text.secondary' }}
            onClick={() => { onClose(); onSettings(); }}>
            <DesignIcon name="gear" size={15} />
          </IconButton>
        </Tooltip>
      </Box>
      <Box sx={{ px: 1.75, pb: 1.25 }}>
        <SegmentedControl
          variant="pill"
          sx={{ display: 'flex' }}
          ariaLabel="Filter"
          value={filter}
          onChange={setFilter}
          options={[
            { id: 'all', label: 'All' },
            { id: 'mentions', label: withCount('Mentions', counts?.mentions_unread) },
            { id: 'alerts', label: withCount('Alerts', counts?.alerts_unread) },
          ]}
        />
      </Box>
      {notice && <Typography variant="caption" component="div" sx={{ px: 1.75, pb: 1, color: notice.severity === 'error' ? 'error.main' : 'text.secondary' }}>{notice.text}</Typography>}
      {page.loading && <LinearProgress />}
      {page.error && <Typography
        variant="body2"
        sx={{
          color: "error.main",
          px: 1.75,
          pb: 1.5
        }}>{page.error}</Typography>}
      {!page.loading && !page.error && page.items.length === 0 && (
        <Typography
          variant="body2"
          sx={{
            color: "text.secondary",
            px: 1.75,
            pb: 2
          }}>Nothing new.</Typography>
      )}
      <Box sx={{ maxHeight: 'min(560px, calc(100dvh - 200px))', overflowY: 'auto' }}>
        {groups.map((g) => (
          <Box key={g.label}>
            <Typography
              variant="overline"
              component="div"
              sx={{
                color: "text.secondary",
                px: 1.75,
                pt: 1,
                pb: 0.5,
                lineHeight: 'normal',
                borderTop: 1,
                borderColor: 'gridline'
              }}>{g.label}</Typography>
            {g.items.map((n) => <NotificationItem key={n.id} item={n} onOpen={open} />)}
          </Box>
        ))}
      </Box>
      {page.next && (
        <>
          <Divider />
          <Box sx={{ textAlign: 'center', py: '9px', bgcolor: 'background.listPane' }}>
            <Link component="button" underline="none" sx={{ fontSize: 12, color: 'primary.dark', verticalAlign: 'top' }} onClick={more}>Show all notifications</Link>
          </Box>
        </>
      )}
    </Box>
  );
}
