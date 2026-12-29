// The Logs screen's list pane (the design's 230 px column): the run's number, pipeline and state, then its steps with
// their state and line counts. The chosen step is filled with the accent.
import { Box, ButtonBase } from '@mui/material';
import { ListPane } from '../../../components/ui';
import { statusLabel, statusTone } from '../../../components/ui/status';
import { formatDuration } from '../../../utils/format';
import { secondsBetween } from '../time';

// A step's mark and its colour by tone: done, running, waiting (and the rarer warning and failure).
const MARK = {
  success: ['✓', 'success.main'], info: ['●', 'info.main'], warning: ['■', 'warning.main'], error: ['!', 'error.main'], neutral: ['○', 'home.faint'],
};
const WAITING = new Set(['pending', 'queued', 'waiting']);

const stepState = (step) => {
  if (WAITING.has(step.status) || !step.started_at) return 'Waiting';
  const detail = step.status === 'running' && step.message
    ? step.message
    : formatDuration(secondsBetween(step.started_at, step.ended_at), { spaced: true });
  return [statusLabel(step.status), detail].filter(Boolean).join(' · ');
};

const compact = (n) => (n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n));

function Row({ active, tone, title, sub, count, onClick }) {
  const [mark, color] = MARK[tone] || MARK.neutral;
  return (
    <ButtonBase
      onClick={onClick}
      aria-current={active ? 'true' : undefined}
      sx={{
        display: 'flex', alignItems: 'center', gap: '8px', p: '7px 10px', borderRadius: '7px', width: '100%', font: 'inherit',
        fontSize: 12, lineHeight: 'normal', textAlign: 'left', justifyContent: 'flex-start',
        bgcolor: active ? 'primary.fill' : 'transparent', color: active ? 'primary.contrastText' : 'text.primary',
        '&:hover': { bgcolor: active ? 'primary.fill' : 'action.hover' },
      }}
    >
      <Box component="span" aria-hidden sx={{ width: 16, textAlign: 'center', fontWeight: 700, color: active ? 'inherit' : color }}>{mark}</Box>
      <Box sx={{ display: 'flex', flexDirection: 'column', flexGrow: 1, minWidth: 0 }}>
        <Box component="span" sx={{ fontWeight: 600 }}>{title}</Box>
        <Box component="span" sx={{ color: active ? 'inherit' : 'text.secondary', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{sub}</Box>
      </Box>
      {count != null && <Box component="span" sx={{ fontSize: 11, color: active ? 'inherit' : 'text.secondary' }}>{compact(count)}</Box>}
    </ButtonBase>
  );
}

export default function LogStepList({ run, nodeId, onPickStep, counts }) {
  const state = run ? `${statusLabel(run.status).toLowerCase()} ${formatDuration(secondsBetween(run.started_at, run.ended_at), { spaced: true })}` : '';
  return (
    <ListPane
      width={230}
      title={run ? `Run #${run.run_number ?? ''}` : 'Logs'}
      subtitle={run ? `${run.pipeline_name} · ${state}` : null}
    >
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
        {(run?.steps || []).map((step) => (
          <Row
            key={step.node_id}
            active={nodeId === step.node_id}
            tone={WAITING.has(step.status) ? 'neutral' : statusTone(step.status)}
            title={step.name}
            sub={stepState(step)}
            count={counts[step.node_id]?.lines}
            onClick={() => onPickStep(step.node_id)}
          />
        ))}
      </Box>
    </ListPane>
  );
}
