// Compare runs of one kind (/compare?kind=train&runs=<id>,<id>,...): the chart and final metrics side by side with the
// best of each row marked, and the settings that differ. A comparison holds runs of one kind only; the metrics are the
// ones the kind's stages declare (`compare` in the stage catalog); setting names and option labels come from the same
// catalog, runs and their metrics from the stored runs. A comparison of two or more runs can be saved by name.
import { useMemo, useState } from 'react';
import { Alert, Box, Button, ButtonBase, LinearProgress, Menu, MenuItem } from '@mui/material';
import { useSearchParams } from 'react-router-dom';
import { Panel, cardHeadSx, useConfirm } from '../../../components/ui';
import ComparisonTable from '../../../components/ui/ComparisonTable';
import PageHeading from '../../../components/ui/PageHeading';
import XYChart from '../../../components/ui/XYChart';
import { STAGE_DEFINITIONS } from '../../../constants/pipelineStages';
import useApiData from '../../../hooks/useApiData';
import { saveBlob } from '../../../utils/download';
import { createComparison, getMetrics, listRuns } from '../api';
import { listReports } from '../../Evaluation/api';
import { KIND_LABELS } from '../RunsView/runKinds';
import { minutesSeconds, runSeconds } from '../RunsView/runText';
import { metricsForKind, stepOfKind } from './compareKinds';
import { flattenSettings, splitKey } from './settingsDiff';
import RunDiffPanel from './RunDiffPanel';
import SettingsDiff from './SettingsDiff';

const COLORS = ['primary.main', 'orange.main', 'secondary.main', 'success.main', 'info.main'];
const MAX_RUNS = 5;
const COMPARABLE = new Set(['running', 'paused', 'completed']);
// The chart's geometry (the design's 520 x 200 card chart): epoch e at x = 36 + 15.8 (e - 1).
const W = 520;
const H = 200;
const PAD = { left: 36, right: 10, top: 30, bottom: 20 };

const number = (r) => (r.run_number != null ? `#${r.run_number}` : String(r.execution_id).slice(0, 8));
const csvCell = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`;
const lastOf = (points) => (points?.length ? points[points.length - 1][1] : null);
const best = (values, way) => {
  const known = values.filter(([, v]) => typeof v === 'number');
  if (known.length < 2) return null;
  return known.reduce((a, b) => ((way === 'max' ? b[1] > a[1] : b[1] < a[1]) ? b : a))[0];
};

/** Catalog fields by key, for setting labels and option labels. Stages of the compared kind come first: several stages
 *  use a key such as `task` for different things, and a run's setting must read as its own stage's field. */
const catalogFields = (kind) => {
  const out = {};
  const own = (d) => (d.compare?.kind === kind ? 0 : 1);
  [...STAGE_DEFINITIONS].sort((a, b) => own(a) - own(b)).forEach((d) => [...(d.fields || []), ...(d.advancedFields || [])].forEach((f) => { if (!out[f.key]) out[f.key] = f; }));
  return out;
};

export default function CompareRuns({ kind, from = null }) {
  const [params, setParams] = useSearchParams();
  const [confirm, confirmDialog] = useConfirm();
  const [notice, setNotice] = useState(null);
  const runs = useApiData(() => listRuns(100), 'runs');
  // Only runs of this kind can be compared with each other.
  const all = useMemo(() => (runs.data || []).filter((r) => r.compare_kind === kind), [runs.data, kind]);
  const fromUrl = (params.get('runs') || '').split(',').filter(Boolean);
  const ids = fromUrl.length ? fromUrl : all.filter((r) => COMPARABLE.has(r.status)).slice(0, 3).map((r) => r.execution_id);
  const chosen = ids.map((id) => all.find((r) => r.execution_id === id)).filter(Boolean);
  const key = ids.join(',');
  const setIds = (next) => setParams({ kind, runs: next.join(',') });
  const [menu, setMenu] = useState(null);
  const [onlyDiff, setOnlyDiff] = useState(true);

  // What this kind lines up is declared by its stages: series of a training step, or the headline of a report.
  const kindMetrics = metricsForKind(STAGE_DEFINITIONS, kind);
  const seriesMetrics = kindMetrics.filter((m) => m.source === 'series');
  const reportMetrics = kindMetrics.filter((m) => m.source === 'report');
  const metrics = useApiData(() => ids.length && seriesMetrics.length && Promise.all(ids.map((id) => getMetrics(id).catch(() => null))), `m|${key}|${kind}`);
  const reports = useApiData(() => (reportMetrics.length ? listReports({ limit: 200 }) : null), `reports|${kind}`);
  const seriesOf = (i, name) => {
    const step = stepOfKind(chosen[i], kind);
    const m = metrics.data?.[i]?.metrics || {};
    return (step && m[step.node_id]?.[name]) || Object.values(m).find((x) => Array.isArray(x?.[name]))?.[name] || [];
  };
  const reportOf = (run) => (reports.data?.items || []).find((x) => x.execution_id === run.execution_id)?.headline || {};

  const columns = chosen.map((r) => ({ key: r.execution_id, label: number(r) }));
  const finalRows = kindMetrics.map((m) => {
    const values = chosen.map((r, i) => [r.execution_id, m.source === 'series' ? lastOf(seriesOf(i, m.key)) : (reportOf(r)[m.key] ?? null)]);
    if (values.every(([, v]) => v === null)) return null;
    return { key: m.key, label: m.label, best: best(values, m.better), values: Object.fromEntries(values.map(([id, v]) => [id, v === null ? '—' : v.toFixed(3)])) };
  }).filter(Boolean);
  const durations = chosen.map((r) => [r.execution_id, r.status === 'completed' ? runSeconds(r) : null]);
  finalRows.push({
    key: 'duration', label: 'Duration', best: best(durations, 'min'),
    values: Object.fromEntries(chosen.map((r, i) => [r.execution_id, r.status === 'completed' ? minutesSeconds(durations[i][1]) || '—' : r.status])),
  });

  // Training settings of each run, labelled from the catalog.
  const fields = catalogFields(kind);
  const show = (k, v) => {
    const option = fields[k]?.options?.find((o) => String(o.value) === String(v));
    if (option) return option.label;
    // Small rates as the designs write them ('3e-4').
    if (typeof v === 'number' && v !== 0 && Math.abs(v) < 0.01) return v.toExponential();
    if (v === undefined || v === null) return '—';
    if (typeof v === 'object') return JSON.stringify(v);
    return String(v);
  };
  // A setting that holds an object (extra parameters, a task) is one row per value inside it, so a difference shows on
  // the value that changed. Its label is the setting's label, then the path inside it.
  const settings = chosen.map((r) => flattenSettings(stepOfKind(r, kind)?.settings));
  const settingKeys = [...new Set(settings.flatMap((s) => Object.keys(s)))];
  const differs = (k) => new Set(settings.map((s) => JSON.stringify(s[k]))).size > 1;
  const labelOf = (k) => {
    const [top, path] = splitKey(k);
    return path ? `${fields[top]?.label || top} › ${path.replaceAll('.', ' › ')}` : fields[k]?.label || k;
  };
  const showAt = (k, v) => (k.includes('.') ? show('', v) : show(k, v));
  const rows = settingKeys.filter((k) => !onlyDiff || differs(k)).map((k) => ({
    key: k, label: labelOf(k), differs: differs(k), values: chosen.map((r, i) => showAt(k, settings[i][k])),
  }));
  const same = settingKeys.filter((k) => !differs(k));

  // The chart shows the first series metric the runs have (accuracy for training); a kind without series has no chart.
  const chartMetric = seriesMetrics.find((m) => chosen.some((_, i) => seriesOf(i, m.key).length)) || null;
  // A scale from the nearest tenths around the data, gridlines every 0.2 down from the top.
  const lines = chosen.map((r, i) => ({ r, i, points: chartMetric ? seriesOf(i, chartMetric.key) : [] }));
  const values = lines.flatMap((l) => l.points.map((p) => p[1]));
  const lo = values.length ? Math.floor(Math.min(...values) * 10) / 10 : 0;
  const hi = values.length ? Math.ceil(Math.max(...values) * 10) / 10 : 1;
  const yTicks = [];
  for (let v = hi; v > lo + 1e-9; v -= 0.2) yTicks.push(Math.round(v * 10) / 10);
  const lastEpoch = Math.max(1, ...lines.flatMap((l) => l.points.map((p) => p[0])));
  const runNames = chosen.length === 2 ? 'both' : chosen.length === 3 ? 'all three' : `all ${chosen.length}`;

  const exportCsv = () => {
    const header = ['', ...columns.map((c) => c.label)];
    const out = [...finalRows.map((r) => [r.label, ...columns.map((c) => r.values[c.key])]), ...rows.map((r) => [r.label, ...r.values])];
    saveBlob(new Blob([[header, ...out].map((l) => l.map(csvCell).join(',')).join('\n')], { type: 'text/csv' }), 'run-comparison.csv');
  };

  // A comparison of two or more runs is kept under a name, to open again from the Compare screen.
  const save = async () => {
    const name = await confirm({ title: 'Save comparison', input: { label: 'Name', value: from?.name || '' }, confirmLabel: 'Save' });
    if (!name) return;
    try {
      await createComparison({ name, run_ids: ids });
      setNotice({ severity: 'success', text: `Saved as “${name}”. Find it under Compare.` });
    } catch (e) {
      setNotice({ severity: 'error', text: e?.detail || e?.message || 'The comparison could not be saved' });
    }
  };

  const chip = { font: 'inherit', display: 'flex', alignItems: 'center', gap: '6px', p: '3px 10px', border: 1, borderColor: 'control', borderRadius: '12px', fontSize: 12, lineHeight: 'normal' };
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '18px', lineHeight: 'normal' }}>
      <PageHeading
        title={`Compare ${(KIND_LABELS[kind] || kind).toLowerCase()} runs`}
        back={{ to: '/compare', label: 'Comparisons' }}
        beside={(
          <Box sx={{ display: 'flex', gap: '6px', ml: '10px', flexWrap: 'wrap' }}>
            {chosen.map((r, i) => (
              <ButtonBase key={r.execution_id} title={`Remove ${number(r)}`} onClick={() => setIds(ids.filter((x) => x !== r.execution_id))} sx={chip}>
                <Box component="span" sx={{ width: 10, height: 3, bgcolor: COLORS[i % COLORS.length] }} />{number(r)}
              </ButtonBase>
            ))}
            <ButtonBase disabled={ids.length >= MAX_RUNS} onClick={(e) => setMenu(e.currentTarget)}
                        sx={{ ...chip, borderStyle: 'dashed', borderColor: 'line.frame', color: 'text.secondary' }}>
              Add run…
            </ButtonBase>
            <Menu anchorEl={menu} open={Boolean(menu)} onClose={() => setMenu(null)}>
              {all.filter((r) => !ids.includes(r.execution_id)).map((r) => (
                <MenuItem key={r.execution_id} sx={{ fontSize: 12 }} onClick={() => { setIds([...ids, r.execution_id]); setMenu(null); }}>
                  {`${number(r)} ${r.pipeline_name}`}
                </MenuItem>
              ))}
            </Menu>
          </Box>
        )}
      >
        <Box component="label" sx={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: 12 }}>
          <input type="checkbox" checked={onlyDiff} onChange={(e) => setOnlyDiff(e.target.checked)} />Only show differences
        </Box>
        <Button variant="outlined" disabled={chosen.length < 2} onClick={save}>Save comparison</Button>
        <Button variant="outlined" disabled={!chosen.length} onClick={exportCsv}>Export CSV</Button>
      </PageHeading>
      {confirmDialog}
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}
      {(runs.loading || metrics.loading || reports.loading) && <LinearProgress />}
      {runs.error && <Alert severity="error">{runs.error}</Alert>}
      {!runs.loading && chosen.length < 2 && <Alert severity="info">Add at least two runs to compare them.</Alert>}
      {!runs.loading && !all.length && <Alert severity="info">{`There are no ${(KIND_LABELS[kind] || kind).toLowerCase()} runs to compare yet.`}</Alert>}

      <Box sx={{ display: 'grid', gap: '14px', gridTemplateColumns: chartMetric ? 'repeat(2, minmax(0, 1fr))' : 'minmax(0, 1fr)' }}>
        {/* The design's chart is an inline svg, which leaves a 5 px line gap under it. */}
        {chartMetric && (
        <Panel variant="card" headerSx={cardHeadSx} title={chartMetric.label} sx={{ gap: '6px', pb: '19px' }}>
          <XYChart
            width={W}
            height={H}
            pad={PAD}
            xDomain={[1, 1 + (W - PAD.left - PAD.right) / 15.8]}
            yDomain={[lo, hi]}
            yTicks={yTicks}
            yFormat={(v) => v.toFixed(1)}
            yLabelAt={{ x: 4, dy: 4 }}
            gridColor="gridline"
            xLabelOffset={14}
            xTicks={[{ value: 1, label: '1', anchor: 'start' }, { value: lastEpoch, label: String(lastEpoch), anchor: 'start' }]}
            legend={false}
            ariaLabel={`${chartMetric.label} by epoch: ${lines.map((l) => `run ${number(l.r)} ${lastOf(l.points)?.toFixed(3) ?? '—'}`).join(', ')}`}
            series={lines.map((l) => ({
              id: l.r.execution_id, color: COLORS[l.i % COLORS.length], points: l.points.map(([x, y]) => ({ x, y })),
              endLabel: l.points.length ? `${number(l.r)} ${lastOf(l.points).toFixed(3)}` : null,
            }))}
          />
        </Panel>
        )}
        <Panel variant="card" headerSx={cardHeadSx} title="Final metrics" sx={{ gap: '8px' }}>
          <ComparisonTable look="grid" ariaLabel="Final metrics" labelHeader="Metric" labelColor="text.primary" columns={columns} rows={finalRows} />
          <Box component="span" sx={{ fontSize: 11, color: 'text.secondary' }}>▲ best in the row</Box>
        </Panel>
      </Box>

      {chosen.length === 2 && <RunDiffPanel a={chosen[0].execution_id} b={chosen[1].execution_id} />}
      <SettingsDiff title={onlyDiff ? 'Setting (differences only)' : 'Setting'} columns={columns} rows={rows} />
      {chosen.length > 1 && same.length > 0 && (
        <Box sx={{ fontSize: 12, color: 'text.secondary' }}>
          {`Same in ${runNames}: ${same.slice(0, 5).map((k) => `${labelOf(k).toLowerCase()} ${showAt(k, settings[0][k])}`).join(', ')}`}
          {same.length > 5 ? ` and ${same.length - 5} more settings.` : '.'}
        </Box>
      )}
    </Box>
  );
}
