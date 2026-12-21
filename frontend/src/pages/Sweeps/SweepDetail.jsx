// One sweep (d21 "Sweeps"): progress, best result and config, pruned trials, compute used, the first parameter
// against the objective, the best-so-far curve and the trial table; pause, resume, stop and train the best config.
import { Alert, Box, Button, LinearProgress, Link, Table, TableBody, TableCell, TableHead, TableRow } from '@mui/material';
import { Link as RouterLink, useNavigate } from 'react-router-dom';
import { alpha } from '@mui/material/styles';
import { Panel, StatTile, StatusDot, cardTableSx, cardHeadSx, designTileSx, useConfirm } from '../../components/ui';
import ActionNotice from '../../components/ui/ActionNotice';
import PageHeading from '../../components/ui/PageHeading';
import XYChart from '../../components/ui/XYChart';
import useApiData from '../../hooks/useApiData';
import usePlannedAction from '../../hooks/usePlannedAction';
import { DIRECTION, STRATEGY, decadeTicks, etaText, halfDecadeDomain, objectiveText, paramSummary, paramValue } from './format';
import { controlSweep, getSweep, getTrials, trainBest } from './api';
import UsedByPipelines from '../Recipes/UsedByPipelines';
import Can from '../../components/ui/Can.jsx';

const LIVE = new Set(['running', 'paused', 'pending']);
const capital = (s) => s.charAt(0).toUpperCase() + s.slice(1);

/** The objective axis: from the 0.05 step below the lowest value to a little above the highest, gridded every 0.05. */
function objectiveAxis(values) {
  if (!values.length) return {};
  const lo = Math.floor(Math.min(...values) * 20) / 20;
  const max = Math.max(...values);
  const hi = max + (max - lo) * 0.08;
  const ticks = [];
  for (let v = lo + 0.05; v <= hi + 1e-9; v += 0.05) ticks.push(Number(v.toFixed(2)));
  return { yDomain: [lo, hi], yTicks: ticks, yFormat: (v) => v.toFixed(2) };
}

export default function SweepDetail({ sweepId }) {
  const navigate = useNavigate();
  const sweep = useApiData(() => getSweep(sweepId), `sweep|${sweepId}`);
  const trials = useApiData(() => getTrials(sweepId), `trials|${sweepId}`);
  const action = usePlannedAction();
  const [confirm, confirmDialog] = useConfirm();
  const s = sweep.data;
  if (sweep.error) return <Alert severity="error">{sweep.error}</Alert>;
  if (!s) return <LinearProgress />;

  const list = [...(trials.data || [])].sort((a, b) => a.number - b.number);
  // The table lists the sweep's chosen trials in its order, or every trial by objective.
  const byNumber = new Map(list.map((t) => [t.number, t]));
  const tableRows = s.table_trials
    ? s.table_trials.map((n) => byNumber.get(n)).filter(Boolean)
    : [...list].sort((a, b) => (b.objective_value ?? -Infinity) - (a.objective_value ?? -Infinity));
  const started = s.trials_completed + s.trials_running + s.trials_pruned + s.trials_failed;
  const space = s.search_space;
  const objective = s.objective;
  // The scatter: the first continuous parameter against the objective; dot size from the first choice parameter.
  const xParam = space.find((p) => p.kind !== 'choice') || space[0];
  const sizeParam = space.find((p) => p.kind === 'choice' && p !== xParam);
  const sizes = sizeParam?.values || [];
  const scored = list.filter((t) => t.objective_value != null);
  const axis = objectiveAxis(scored.map((t) => t.objective_value));
  const better = (a, b) => (objective.direction === 'maximize' ? Math.max(a, b) : Math.min(a, b));
  const bestCurve = scored.reduce((acc, t) => {
    const prev = acc.length ? acc[acc.length - 1].y : null;
    const y = prev == null ? t.objective_value : better(prev, t.objective_value);
    return [...acc, { x: t.number, y, tip: `after trial ${t.number}: ${objectiveText(y)}` }];
  }, []);
  const logX = xParam?.kind === 'log_uniform' && xParam.low && xParam.high;

  const act = async (name) => {
    if (name === 'stop' && !(await confirm({
      title: 'Stop this sweep?',
      message: 'No new trials start and the running ones are stopped. A stopped sweep cannot be resumed.',
      confirmLabel: 'Stop sweep', destructive: true,
    }))) return;
    const res = await action.run(() => controlSweep(sweepId, name), `Sweep ${name === 'stop' ? 'stopped' : name === 'pause' ? 'paused' : 'resumed'}.`);
    if (res) sweep.reload();
  };
  const runBest = async () => {
    const res = await action.run(() => trainBest(sweepId), 'Training the best config.');
    if (res?.execution_id) navigate('/dashboard?tab=runs');
  };

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px', mt: '-18px', lineHeight: 'normal' }}>
      <PageHeading
        title={`Sweep "${s.name}"`}
        subtitle={`${STRATEGY[s.strategy] || s.strategy} · ${DIRECTION[objective.direction]} ${objective.label} · ${s.max_trials} trials, ${s.parallel_trials} in parallel`}
      >
        <StatusDot status={s.status} label={`${capital(s.status)} · ${started} of ${s.max_trials}`} sx={{ display: 'inline', fontWeight: 400, lineHeight: 'normal', '& > span': { display: 'inline-block', mr: '5px', verticalAlign: '1px' } }} />
        {LIVE.has(s.status) && (
          <>
            <Can action="write" what="control a sweep"><Button variant="outlined" disabled={action.busy} onClick={() => act(s.status === 'paused' ? 'resume' : 'pause')}>
              {s.status === 'paused' ? 'Resume' : 'Pause'}
            </Button></Can>
            <Can action="write" what="control a sweep"><Button variant="outlined" disabled={action.busy} onClick={() => act('stop')}>Stop</Button></Can>
          </>
        )}
        <Can action="write" what="start a training run"><Button variant="contained" disabled={action.busy || !s.best} onClick={runBest}>Train Best Config</Button></Can>
      </PageHeading>
      <LinearProgress variant="determinate" value={(100 * started) / (s.max_trials || 1)}
                      sx={{ mx: '-20px', mb: '2px', height: 3, bgcolor: 'divider', '& .MuiLinearProgress-bar': { transition: 'none' } }} />
      <UsedByPipelines recipeId={s.recipe_id} />
      <ActionNotice notice={action.notice} onClose={action.clear} />
      {confirmDialog}

      <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: '10px' }}>
        <StatTile sx={designTileSx} label={`Best ${objective.label}`} value={s.best ? objectiveText(s.best.value) : '—'} hint={s.best ? `trial ${s.best.trial_number}` : 'no finished trial yet'} />
        <StatTile sx={designTileSx} label="Best config"
                  value={<Box component="span" sx={{ display: 'block', fontSize: 14, fontWeight: 600, py: '3px' }}>{s.best ? paramSummary(s.best.params, space) : '—'}</Box>}
                  hint={s.best ? `found after ${s.best.trial_number} trials` : undefined} />
        <StatTile sx={designTileSx} label="Stopped early" value={s.trials_pruned} hint={s.pruner.kind === 'median' ? `median pruning at epoch ${s.pruner.warmup_epochs}` : 'no pruning'} />
        <StatTile sx={designTileSx} label="Compute used" value={`${s.compute_hours} h`} hint={etaText(s.eta_seconds)} />
      </Box>

      <Box sx={{ display: 'grid', gap: '14px', gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1fr)' }}>
        <Panel variant="card" headerSx={cardHeadSx} title={`${xParam?.label || 'Parameter'} vs ${objective.label}`}
               actions={sizeParam && <Box component="span" sx={{ fontSize: 11, color: 'text.secondary' }}>{`dot size = ${sizeParam.label.toLowerCase()}`}</Box>}>
          <XYChart
            look="card"
            {...axis}
            xLog={xParam?.kind === 'log_uniform'}
            series={[{
              id: 'trials', label: 'Trials', line: false, dots: true,
              points: scored.filter((t) => typeof t.params[xParam?.key] === 'number').map((t) => ({
                x: t.params[xParam.key], y: t.objective_value,
                r: sizeParam ? 4 + 1.5 * Math.max(0, sizes.indexOf(t.params[sizeParam.key])) : 4.5,
                fill: s.best?.trial_number === t.number ? 'success' : undefined,
                tip: `Trial ${t.number}: ${paramSummary(t.params, space)}, ${objective.label} ${objectiveText(t.objective_value)}`,
              })),
            }]}
            xTicks={logX ? decadeTicks(xParam.low, xParam.high) : undefined}
            xDomain={xParam?.low != null && xParam?.high != null ? (logX ? halfDecadeDomain(xParam.low, xParam.high) : [xParam.low, xParam.high]) : undefined}
            ariaLabel={`${xParam?.label} against ${objective.label} for each trial`}
          />
        </Panel>
        <Panel variant="card" headerSx={cardHeadSx} title={`Best ${objective.metric_label || objective.label} so far`} actions={<Box component="span" sx={{ fontSize: 11, color: 'text.secondary' }}>by trial</Box>}>
          <XYChart look="card" {...axis} series={[{ id: 'best', label: 'Best so far', points: bestCurve }]} ariaLabel={`Best ${objective.label} after each trial`} />
        </Panel>
      </Box>

      <Panel variant="card" headerSx={cardHeadSx} title="Trials" sx={{ pb: '6px' }}>
        <Table aria-label="Trials" sx={cardTableSx}>
          <TableHead>
            <TableRow>
              <TableCell>Trial</TableCell>
              <TableCell>Status</TableCell>
              {space.map((p) => <TableCell key={p.key} align="right">{p.label}</TableCell>)}
              <TableCell align="right">Epochs</TableCell>
              <TableCell align="right">{objective.short_label || objective.label}</TableCell>
              <TableCell />
            </TableRow>
          </TableHead>
          <TableBody>
            {tableRows.map((t) => {
              const isBest = s.best?.trial_number === t.number;
              return (
                <TableRow key={t.number} sx={isBest ? { bgcolor: (th) => alpha(th.palette.success.main, 0.06) } : undefined}>
                  <TableCell>{`#${t.number}`}</TableCell>
                  <TableCell><StatusDot status={t.status === 'pruned' ? 'stopped' : t.status} label={capital(t.status)} sx={{ display: 'inline', fontWeight: 400, '& > span': { display: 'inline-block', mr: '5px', verticalAlign: '1px' } }} /></TableCell>
                  {space.map((p) => (
                    <TableCell key={p.key} align="right">{p.key in t.params ? paramValue(t.params[p.key], p.kind === 'log_uniform' ? 1 : 0) : '—'}</TableCell>
                  ))}
                  <TableCell align="right">{t.status === 'running' ? `${t.epochs_completed} / ${t.epochs_total}` : t.epochs_completed}</TableCell>
                  <TableCell align="right" sx={{ fontWeight: isBest ? 700 : 400 }}>{objectiveText(t.objective_value)}</TableCell>
                  <TableCell>{t.execution_id && <Link component={RouterLink} to="/dashboard?tab=runs" underline="none" sx={{ fontSize: 12, color: 'primary.dark' }}>Open</Link>}</TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      </Panel>
    </Box>
  );
}
