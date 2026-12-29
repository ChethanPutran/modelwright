// src/pages/Dashboard/components/DataCollectionMonitor.jsx
//
// Live view of a multi-scraper data collection run: overall totals, one row
// per scraper (kind, state, current activity, counts) and an activity feed.

import React, { useState } from 'react';
import {
  Box, Card, CardContent, Chip, Collapse, IconButton, LinearProgress,
  Link, Stack, Tooltip, Typography,
} from '@mui/material';
import {
  Language, MenuBook, School, Public, ExpandLess, ExpandMore, Close,
  ErrorOutlineOutlined, WarningAmber, InfoOutlined, Pause, PlayArrow, Stop,
} from '@mui/icons-material';
import Can from '../../../components/ui/Can.jsx';

// Icons and colours per scraper kind and state; the labels come with the snapshot (kind_label, state_label).
const KIND = {
  web: { icon: Language, color: '#0284c7' },
  encyclopedia: { icon: Public, color: '#7c3aed' },
  academic: { icon: School, color: '#b45309' },
  book: { icon: MenuBook, color: '#15803d' },
};

const STATE = {
  queued: 'default',
  searching: 'secondary',
  fetching: 'info',
  waiting: 'default',
  paused: 'warning',
  done: 'success',
  stopped: 'warning',
  failed: 'error',
  cancelled: 'warning',
};

const RUN_STATE = {
  running: 'info',
  completed: 'success',
  failed: 'error',
  cancelled: 'warning',
};

const ACTIVE = new Set(['searching', 'fetching']);
const FINISHED = new Set(['done', 'stopped', 'failed', 'cancelled']);

// Pause/resume + stop buttons; `onAction(action)` returns a promise.
const ControlButtons = ({ paused, onAction, size = 'small', what }) => {
  const [busy, setBusy] = useState(false);
  const act = async (action) => {
    setBusy(true);
    try {
      await onAction(action);
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <Tooltip title={paused ? `Resume ${what}` : `Pause ${what}`}>
        <span>
          <Can action="write" what="pause collection"><IconButton size={size} disabled={busy} onClick={() => act(paused ? 'resume' : 'pause')}>
            {paused ? <PlayArrow fontSize="small" /> : <Pause fontSize="small" />}
          </IconButton></Can>
        </span>
      </Tooltip>
      <Tooltip title={`Stop ${what} (keeps what was collected)`}>
        <span>
          <Can action="write" what="stop collection"><IconButton size={size} disabled={busy} color="error" onClick={() => act('stop')}>
            <Stop fontSize="small" />
          </IconButton></Can>
        </span>
      </Tooltip>
    </>
  );
};

const formatChars = (n = 0) =>
  n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : String(n);

const formatDuration = (s = 0) => {
  const m = Math.floor(s / 60);
  const sec = Math.round(s % 60);
  return m ? `${m}m ${sec}s` : `${sec}s`;
};

const formatTime = (iso) => {
  try {
    return new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  } catch {
    return '';
  }
};

const Stat = ({ label, value, color }) => (
  <Box sx={{ minWidth: 0 }}>
    <Typography
      variant="caption"
      sx={{
        color: "text.secondary",
        display: 'block',
        lineHeight: 1.2
      }}>
      {label}
    </Typography>
    <Typography variant="body2" sx={{ fontWeight: 600, color }}>{value}</Typography>
  </Box>
);

const ScraperRow = ({ scraper, onControl }) => {
  const kind = KIND[scraper.kind] || KIND.web;
  const state = STATE[scraper.state] || STATE.queued;
  const KindIcon = kind.icon;
  const share = scraper.quota ? Math.min(100, (100 * scraper.collected) / scraper.quota) : 0;
  const active = ACTIVE.has(scraper.state);

  return (
    <Box
      sx={{
        p: 1.25, borderRadius: 1.5, border: 1, borderColor: 'divider',
        borderLeft: 4, borderLeftColor: kind.color,
        bgcolor: active ? 'action.hover' : 'background.paper',
      }}
    >
      <Stack
        direction="row"
        spacing={1}
        sx={{
          alignItems: "center",
          mb: 0.5
        }}>
        <KindIcon sx={{ fontSize: 18, color: kind.color }} />
        <Typography variant="subtitle2" sx={{ flexGrow: 1 }} noWrap>
          {scraper.name}
        </Typography>
        <Chip label={scraper.kind_label || scraper.kind} size="small" variant="outlined" sx={{ height: 20, fontSize: 12 }} />
        <Chip label={scraper.state_label || scraper.state} size="small" color={state} sx={{ height: 20, fontSize: 12 }} />
        {onControl && !FINISHED.has(scraper.state) && (
          <ControlButtons
            what={scraper.name}
            paused={scraper.state === 'paused'}
            onAction={(action) => onControl(scraper.id, action)}
          />
        )}
      </Stack>

      <Tooltip title={scraper.last_error && scraper.state === 'failed' ? scraper.last_error : scraper.activity || ''}>
        <Typography
          variant="body2"
          color={scraper.state === 'failed' ? 'error.main' : 'text.secondary'}
          noWrap
          sx={{ fontSize: 12.5 }}
        >
          {scraper.activity}
        </Typography>
      </Tooltip>
      {scraper.current_url && active && (
        <Link href={scraper.current_url} target="_blank" rel="noreferrer" variant="caption" noWrap
              sx={{ display: 'block', maxWidth: '100%', overflow: 'hidden', textOverflow: 'ellipsis' }}>
          {scraper.current_url}
        </Link>
      )}

      <Stack
        direction="row"
        spacing={1}
        sx={{
          alignItems: "center",
          mt: 0.75
        }}>
        <LinearProgress
          variant={scraper.state === 'searching' ? 'indeterminate' : 'determinate'}
          value={share}
          sx={{ flexGrow: 1, height: 6, borderRadius: 3 }}
          color={scraper.state === 'failed' ? 'error' : scraper.state === 'done' ? 'success' : 'primary'}
        />
        <Typography variant="caption" sx={{ fontWeight: 600, minWidth: 48, textAlign: 'right' }}>
          {scraper.collected}/{scraper.quota}
        </Typography>
      </Stack>

      <Stack direction="row" spacing={2} sx={{ mt: 0.75 }}>
        <Stat label="Found" value={scraper.found} />
        <Stat label="Fetched" value={scraper.attempted} />
        <Stat label="Rejected" value={scraper.rejected} />
        <Stat label="Errors" value={scraper.errors} color={scraper.errors ? 'error.main' : undefined} />
        <Stat label="Text" value={formatChars(scraper.characters)} />
      </Stack>
    </Box>
  );
};

const EventIcon = ({ level }) =>
  level === 'error' ? <ErrorOutlineOutlined sx={{ fontSize: 14, color: 'error.main' }} />
    : level === 'warning' ? <WarningAmber sx={{ fontSize: 14, color: 'warning.main' }} />
      : <InfoOutlined sx={{ fontSize: 14, color: 'text.disabled' }} />;

export const DataCollectionMonitor = ({ snapshot, onClose, onControl }) => {
  const [showFeed, setShowFeed] = useState(true);
  if (!snapshot) return null;

  const run = RUN_STATE[snapshot.state] || RUN_STATE.running;
  const running = snapshot.state === 'running';
  const scrapers = snapshot.scrapers || [];
  const events = snapshot.events || [];

  return (
    <Card elevation={6}>
      <CardContent sx={{ pb: '12px !important' }}>
        <Stack
          direction="row"
          spacing={1}
          sx={{
            alignItems: "center",
            mb: 1
          }}>
          <Box sx={{ flexGrow: 1, minWidth: 0 }}>
            <Typography variant="subtitle1" sx={{ fontWeight: 700, lineHeight: 1.2 }} noWrap>
              Data collection
            </Typography>
            <Typography variant="caption" noWrap sx={{
              color: "text.secondary"
            }}>
              Topic: “{snapshot.topic}”
            </Typography>
          </Box>
          <Chip
            label={running && snapshot.control === 'paused' ? 'Paused' : (snapshot.state_label || snapshot.state)}
            color={running && snapshot.control === 'paused' ? 'warning' : run}
            size="small"
          />
          {onControl && running && (
            <ControlButtons
              what="all scrapers"
              paused={snapshot.control === 'paused'}
              onAction={(action) => onControl(null, action)}
            />
          )}
          {onClose && (
            <IconButton size="small" onClick={onClose} title="Hide">
              <Close fontSize="small" />
            </IconButton>
          )}
        </Stack>

        <Stack direction="row" spacing={2.5} sx={{ mb: 0.75 }}>
          <Stat label="Documents" value={`${snapshot.total_collected} / ${snapshot.limit}`} />
          <Stat label="Text collected" value={formatChars(snapshot.total_characters)} />
          <Stat label="Active scrapers" value={`${snapshot.active_scrapers} / ${scrapers.length}`} />
          <Stat label="Elapsed" value={formatDuration(snapshot.elapsed_seconds)} />
        </Stack>
        <LinearProgress
          variant="determinate"
          value={snapshot.progress || 0}
          sx={{ height: 8, borderRadius: 4, mb: 1.5 }}
          color={snapshot.state === 'failed' ? 'error' : running ? 'primary' : 'success'}
        />

        <Stack spacing={1}>
          {scrapers.map((s) => (
            <ScraperRow key={s.id} scraper={s} onControl={running ? onControl : undefined} />
          ))}
        </Stack>

        <Stack
          direction="row"
          sx={{
            alignItems: "center",
            mt: 1.5
          }}>
          <Typography variant="subtitle2" sx={{ flexGrow: 1 }}>
            Activity
          </Typography>
          <IconButton size="small" onClick={() => setShowFeed((v) => !v)}>
            {showFeed ? <ExpandLess fontSize="small" /> : <ExpandMore fontSize="small" />}
          </IconButton>
        </Stack>
        <Collapse in={showFeed}>
          <Box sx={{ maxHeight: 160, overflowY: 'auto', pr: 0.5 }}>
            {events.length === 0 && (
              <Typography variant="caption" sx={{
                color: "text.secondary"
              }}>No activity yet</Typography>
            )}
            {events.map((e, i) => (
              <Stack
                key={`${e.time}-${i}`}
                direction="row"
                spacing={0.75}
                sx={{
                  alignItems: "flex-start",
                  py: 0.25
                }}>
                <EventIcon level={e.level} />
                <Typography
                  variant="caption"
                  sx={{
                    color: "text.disabled",
                    minWidth: 58
                  }}>
                  {formatTime(e.time)}
                </Typography>
                <Typography variant="caption" sx={{ fontWeight: 600, minWidth: 86 }} noWrap>
                  {e.scraper}
                </Typography>
                <Typography
                  variant="caption"
                  sx={{
                    color: "text.secondary",
                    wordBreak: 'break-word'
                  }}>
                  {e.message}
                </Typography>
              </Stack>
            ))}
          </Box>
        </Collapse>
      </CardContent>
    </Card>
  );
};
