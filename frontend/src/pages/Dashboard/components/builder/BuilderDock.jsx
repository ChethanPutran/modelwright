// The dock under the pipeline canvas (Workspace design): the running step's log, the pipeline's problems and a
// pointer to the run's metrics, 150 px high.
import { Box, ButtonBase, Link } from '@mui/material';
import { MONO_STACK } from '../../../../components/Theme';

export const DOCK_HEIGHT = 150;

const TAB_SX = (on) => ({ fontSize: 12, fontWeight: on ? 600 : 400, color: on ? 'text.primary' : 'text.secondary', lineHeight: 'normal', fontFamily: 'inherit' });

export default function BuilderDock({ tab, onTab, logLines, problems, liveLabel, onOpenRuns }) {
  const tabs = [
    { id: 'log', label: 'Log' },
    { id: 'problems', label: `Problems (${problems.length})` },
    { id: 'metrics', label: 'Metrics' },
  ];
  return (
    <Box component="section" aria-label="Run output" sx={{ height: DOCK_HEIGHT, boxSizing: 'content-box', flexShrink: 0, borderTop: 1, borderColor: 'divider', display: 'flex', flexDirection: 'column', lineHeight: 'normal' }}>
      <Box role="tablist" sx={{ display: 'flex', alignItems: 'center', whiteSpace: 'nowrap', gap: '14px', p: '6px 14px', borderBottom: 1, borderColor: 'graph.softLine', fontSize: 12 }}>
        {tabs.map((t) => (
          <ButtonBase key={t.id} role="tab" aria-selected={tab === t.id} disableRipple onClick={() => onTab(t.id)} sx={TAB_SX(tab === t.id)}>{t.label}</ButtonBase>
        ))}
        <Box sx={{ flexGrow: 1 }} />
        {liveLabel && <Box component="span" sx={{ color: 'text.secondary' }}>{liveLabel}</Box>}
      </Box>
      <Box role="tabpanel" sx={{ flexGrow: 1, p: '8px 14px', fontFamily: MONO_STACK, fontSize: 12, lineHeight: 1.6, color: 'home.textStrong', overflow: 'auto', overflowWrap: 'anywhere' }}>
        {tab === 'log' && (logLines.length ? logLines.map((line, i) => <div key={i}>{line}</div>) : <Box sx={{ color: 'text.secondary' }}>No run output yet.</Box>)}
        {tab === 'problems' && (problems.length
          ? problems.map((p, i) => <Box key={i} sx={{ color: p.severity === 'error' ? 'error.main' : 'warning.main' }}>{p.message}</Box>)
          : <Box sx={{ color: 'text.secondary' }}>No problems found.</Box>)}
        {tab === 'metrics' && (
          <Box sx={{ color: 'text.secondary' }}>
            Charts of each step&apos;s metrics are on the run&apos;s page. <Link component="button" onClick={onOpenRuns} sx={{ fontFamily: 'inherit', fontSize: 'inherit', verticalAlign: 'baseline' }}>Open runs</Link>
          </Box>
        )}
      </Box>
    </Box>
  );
}
