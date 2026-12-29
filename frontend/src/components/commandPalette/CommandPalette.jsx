// Global quick-open (redesign screen "CommandPalette"), Cmd/Ctrl+K: the app's pages (the sidebar sections) and the
// project's actions, runs, models, datasets and people from GET /search. ↑↓ move, ↵ opens, esc closes.
import { useEffect, useMemo, useState } from 'react';
import { Box, Dialog, InputBase, LinearProgress, Typography } from '@mui/material';
import { Person as PersonIcon } from '@mui/icons-material';
import DesignIcon from '../ui/DesignIcon.jsx';
import { useNavigate } from 'react-router-dom';
import { PAGES, forRole, itemHref } from '../../navigation/sections.js';
import usePermissions from '../../hooks/usePermissions.js';
import { OPEN_PALETTE_EVENT } from './openPalette.js';
import { objectPath } from '../../navigation/objectRoutes';
import { errorText, PLANNED_ACTION_TEXT, runAction } from '../../utils/plannedAction';
import { runPipeline, search } from './api';
import { matchPages, parseQuery } from './paletteQuery';

const DEBOUNCE_MS = 180;
// The design's icon per result kind (presentation only).
const KIND_ICON = {
  action: 'bolt', run: 'runs', pipeline: 'runs', model_version: 'cubeOutline', model_graph: 'cubeOutline', dataset: 'database',
  template: 'page', page: 'page', evaluation_report: 'shieldCheck',
};

function Row({ item, active, onHover, onOpen }) {
  return (
    <Box
      role="option"
      aria-selected={active}
      onMouseMove={onHover}
      onClick={onOpen}
      sx={{
        display: 'flex', alignItems: 'center', gap: 1.25, height: 34, px: 1.25, borderRadius: '7px', cursor: 'pointer',
        fontSize: 13, bgcolor: active ? 'primary.fill' : 'transparent', color: active ? 'primary.contrastText' : 'text.primary',
      }}
    >
      {item.kind === 'person'
        ? <PersonIcon sx={{ fontSize: 16, color: active ? 'inherit' : 'primary.main' }} />
        : <DesignIcon name={KIND_ICON[item.kind] || 'page'} size={16} sx={{ color: active ? 'inherit' : 'primary.main' }} />}
      <Typography noWrap sx={{ fontSize: 13, lineHeight: 'normal', flexGrow: 1 }}>{item.label}</Typography>
      {item.hint && <Typography sx={{ fontSize: 12, lineHeight: 'normal', color: active ? 'inherit' : 'text.secondary' }}>{item.hint}</Typography>}
    </Box>
  );
}

function Palette({ onClose, isDarkMode, onToggleTheme }) {
  const navigate = useNavigate();
  const [text, setText] = useState('');
  const admin = usePermissions().can('admin', true); // Compute and Settings are offered to platform admins only
  const [result, setResult] = useState({ key: '', groups: [], error: null });
  const [active, setActive] = useState(0);
  const [notice, setNotice] = useState(null);
  const { q, scope } = parseQuery(text);
  const key = `${scope}:${q}`;
  const searching = q !== '' || scope !== 'all';

  useEffect(() => {
    if (!searching) return undefined;
    let cancelled = false;
    const timer = setTimeout(() => {
      search(q, scope)
        .then((groups) => { if (!cancelled) setResult({ key, groups: Array.isArray(groups) ? groups : [], error: null }); })
        .catch((e) => { if (!cancelled) setResult({ key, groups: [], error: errorText(e) }); });
    }, DEBOUNCE_MS);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [q, scope, key, searching]);

  const groups = useMemo(() => {
    const out = searching && result.key === key ? result.groups.filter((g) => g.items.length) : [];
    const pages = scope === 'all' ? matchPages(forRole(PAGES, admin), q) : [];
    if (pages.length) {
      out.push({ kind: 'goto', label: 'Go to', items: pages.map((p) => ({ id: `page:${p.id}`, kind: 'page', label: p.label, href: itemHref(p) })) });
    }
    // Appearance has no control on screen (the designs show none); it is switched from here.
    const appearance = isDarkMode ? 'Use light appearance' : 'Use dark appearance';
    if (onToggleTheme && scope === 'all' && matchPages([{ label: `${appearance} theme mode` }], q).length) {
      out.push({ kind: 'appearance', label: 'Appearance', items: [{ id: 'appearance', kind: 'page', label: appearance, run: onToggleTheme }] });
    }
    return out;
  }, [searching, result, key, scope, q, isDarkMode, onToggleTheme, admin]);
  const flat = groups.flatMap((g) => g.items);
  const current = Math.min(active, Math.max(flat.length - 1, 0));

  const perform = async (item, newTab = false) => {
    if (item.run) { onClose(); item.run(); return; }
    const path = item.href || objectPath(item.target);
    if (path && newTab) { window.open(path, '_blank', 'noopener'); return; }
    if (path) { onClose(); navigate(path); return; }
    const act = item.action;
    if (act?.action === 'new_project') { onClose(); navigate('/projects?new=1'); return; }
    if (act?.action === 'upload_dataset') { onClose(); navigate('/datasets'); return; }
    if (act?.action === 'run_pipeline') {
      const outcome = await runAction(() => runPipeline(act.params.pipeline_id));
      if (outcome.data) { onClose(); navigate('/dashboard?tab=runs'); } else setNotice(outcome);
      return;
    }
    setNotice({ severity: 'info', text: PLANNED_ACTION_TEXT });
  };

  const onKeyDown = (e) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); setActive(Math.min(current + 1, flat.length - 1)); }
    if (e.key === 'ArrowUp') { e.preventDefault(); setActive(Math.max(current - 1, 0)); }
    if (e.key === 'Enter' && flat[current]) { e.preventDefault(); perform(flat[current], e.metaKey || e.ctrlKey); }
  };

  // Index in `flat` of each group's first item, for keyboard selection.
  const starts = groups.map((_, gi) => groups.slice(0, gi).reduce((n, g) => n + g.items.length, 0));
  return (
    <Box role="dialog" aria-label="Command palette" onKeyDown={onKeyDown}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.25, px: 2.25, py: 1.75, borderBottom: 1, borderColor: 'divider' }}>
        <DesignIcon name="search" size={18} strokeWidth={2} sx={{ color: 'text.secondary' }} />
        <InputBase
          autoFocus
          fullWidth
          value={text}
          placeholder="Search or jump to…"
          onChange={(e) => { setText(e.target.value); setActive(0); setNotice(null); }}
          inputProps={{ 'aria-label': 'Search', role: 'combobox', 'aria-expanded': true }}
          sx={{ fontSize: 18, lineHeight: 'normal', '& input': { p: 0, height: 'auto', lineHeight: 'normal' } }}
        />
        <Box component="kbd" sx={{ fontSize: 12, lineHeight: 'normal', fontFamily: 'inherit', color: 'text.secondary', border: 1, borderColor: 'control', borderRadius: '4px', px: 0.75, py: '1px' }}>esc</Box>
      </Box>
      {searching && result.key !== key && <LinearProgress sx={{ height: 2 }} />}
      <Box role="listbox" aria-label="Results" sx={{ px: 1, pt: 0.75, pb: 1, maxHeight: 'min(480px, calc(100dvh - 260px))', overflowY: 'auto' }}>
        {notice && <Typography variant="caption" component="div" sx={{ px: 1.25, py: 0.75, color: notice.severity === 'error' ? 'error.main' : 'text.secondary' }}>{notice.text}</Typography>}
        {result.error && result.key === key && <Typography
          variant="caption"
          component="div"
          sx={{
            color: "error.main",
            px: 1.25,
            py: 0.75
          }}>{result.error}</Typography>}
        {groups.map((g, gi) => (
          <Box key={g.kind}>
            <Typography
              variant="overline"
              component="div"
              sx={{
                color: "text.secondary",
                px: 1.25,
                pt: 1.25,
                pb: 0.5,
                lineHeight: 'normal'
              }}>{g.label}</Typography>
            {g.items.map((item, j) => {
              const i = starts[gi] + j;
              return <Row key={item.id} item={item} active={i === current} onHover={() => setActive(i)} onOpen={() => perform(item)} />;
            })}
          </Box>
        ))}
        {!groups.length && (!searching || result.key === key) && (
          <Typography
            variant="body2"
            sx={{
              color: "text.secondary",
              px: 1.25,
              py: 1.5
            }}>No matches.</Typography>
        )}
      </Box>
      <Box sx={{ display: 'flex', gap: 2, px: 2.25, py: '9px', borderTop: 1, borderColor: 'divider', bgcolor: 'background.listPane', fontSize: 12, color: 'text.secondary' }}>
        <span>↑↓ move</span><span>↵ open</span><span>⌘↵ open in new tab</span><Box sx={{ flexGrow: 1 }} /><span>Type &gt; for actions, # for runs, @ for people</span>
      </Box>
    </Box>
  );
}

/** Mount once in the app shell; opens on Cmd/Ctrl+K. */
export default function CommandPalette({ isDarkMode = false, onToggleTheme }) {
  const [open, setOpen] = useState(false);

  useEffect(() => {
    const onKey = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); setOpen((v) => !v); }
    };
    const onOpen = () => setOpen(true);
    window.addEventListener('keydown', onKey);
    window.addEventListener(OPEN_PALETTE_EVENT, onOpen);
    return () => {
      window.removeEventListener('keydown', onKey);
      window.removeEventListener(OPEN_PALETTE_EVENT, onOpen);
    };
  }, []);

  return (
    <Dialog
      open={open}
      onClose={() => setOpen(false)}
      fullWidth
      maxWidth={false}
      sx={{ '& .MuiDialog-container': { alignItems: 'flex-start' } }}
      slotProps={{ backdrop: { sx: { bgcolor: 'home.scrim' } }, paper: { sx: { width: 642, maxWidth: '90vw', mt: { xs: '16px', sm: '110px' }, borderRadius: '14px', borderColor: 'line.frame', boxShadow: '0 30px 80px rgba(0,0,0,0.30)' } } }}
    >
      {open && <Palette onClose={() => setOpen(false)} isDarkMode={isDarkMode} onToggleTheme={onToggleTheme} />}
    </Dialog>
  );
}
