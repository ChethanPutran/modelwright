// What a table, time series or text dataset holds (the profile) and the target column to predict: shown under the
// class balance and quality checks of the Datasets screen and of the dataset explorer.
import { useState } from 'react';
import { Alert, Box, Button, Table, TableBody, TableCell, TableHead, TableRow } from '@mui/material';
import { Panel, cardHeadSx } from '../../components/ui';
import Can from '../../components/ui/Can';
import DistributionBars from '../../components/ui/DistributionBars';
import Heatmap from '../../components/ui/Heatmap';
import KeyValueList from '../../components/ui/KeyValueList';
import {
  columnSummary, correlationShades, figure, kindLabel, percent, seasonLabel, stamp, stationarityLabel, stepLabel, targetCandidates,
  trendLabel,
} from '../../utils/datasetProfile';
import { setTarget } from './api';

const note = { fontSize: 11, color: 'text.secondary' };
const cell = { fontSize: 12, py: '5px', px: '8px', whiteSpace: 'nowrap' };
const selectSx = { height: 26, border: 1, borderColor: 'line.frame', borderRadius: '6px', font: 'inherit', fontSize: 12, color: 'text.primary', bgcolor: 'background.paper' };
const grid = { display: 'grid', gap: '14px', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))' };

function Figures({ items }) {
  return (
    <Box sx={{ display: 'flex', gap: '24px', flexWrap: 'wrap' }}>
      {items.map(([label, value]) => (
        <Box key={label} sx={{ display: 'flex', flexDirection: 'column', lineHeight: 'normal' }}>
          <Box component="span" sx={note}>{label}</Box>
          <Box component="span" sx={{ fontSize: 17, fontWeight: 700 }}>{value}</Box>
        </Box>
      ))}
    </Box>
  );
}

function Histogram({ bins, unit = '', label }) {
  if (!bins?.length) return null;
  return (
    <DistributionBars
      look="design"
      height={110}
      bars={bins.map((b) => ({ key: b.lo, value: b.count, tip: `${figure(b.lo)}–${figure(b.hi)}${unit}: ${b.count.toLocaleString()}` }))}
      range={[figure(bins[0].lo), figure(bins[bins.length - 1].hi)]}
      ariaLabel={label}
    />
  );
}

function TargetPicker({ datasetId, version, columns, setting, onChange }) {
  const [column, setColumn] = useState(setting?.column || '');
  const [task, setTaskValue] = useState(setting?.task || 'auto');
  const [error, setError] = useState(null);
  const [saving, setSaving] = useState(false);
  const save = async (next) => {
    setSaving(true);
    setError(null);
    try {
      await setTarget(datasetId, version, next);
      onChange();
    } catch (err) {
      setError(err?.message || String(err));
    } finally {
      setSaving(false);
    }
  };
  return (
    <Panel variant="card" headerSx={cardHeadSx} title="Target column" actions={<Box component="span" sx={note}>the column a model should predict</Box>}>
      <Box sx={{ display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap' }}>
        <Box component="select" aria-label="Target column" value={column} onChange={(e) => setColumn(e.target.value)} sx={selectSx}>
          <option value="">None</option>
          {targetCandidates(columns).map((c) => <option key={c.name} value={c.name}>{`${c.name} (${kindLabel(c.kind)})`}</option>)}
        </Box>
        <Box component="select" aria-label="Task" value={task} onChange={(e) => setTaskValue(e.target.value)} sx={selectSx}>
          <option value="auto">Task: detect</option>
          <option value="classification">Classification</option>
          <option value="regression">Regression</option>
        </Box>
        <Can action="write" what="set the target column">
          <Button variant="outlined" disabled={saving || (column === (setting?.column || '') && task === (setting?.task || 'auto'))}
                  onClick={() => save({ column: column || null, task })}>
            {column ? 'Save' : 'Clear'}
          </Button>
        </Can>
      </Box>
      {error && <Alert severity="error">{error}</Alert>}
      {!setting && <Box component="span" sx={note}>Pick a column to see its class balance or distribution, a baseline score, feature importance and leakage suspects.</Box>}
    </Panel>
  );
}

function TargetResults({ target }) {
  const baseline = target.baseline;
  return (
    <Panel variant="card" headerSx={cardHeadSx} title={`Target: ${target.column}`} actions={<Box component="span" sx={note}>{target.task}</Box>}>
      <KeyValueList look="grid" labelWidth={110} rows={[
        ['Missing target', target.missing ? target.missing.toLocaleString() : null],
        ['Imbalance', target.imbalance_ratio ? `${target.imbalance_ratio} : 1` : null],
      ]} />
      {baseline && (
        <Figures items={[
          [baseline.metric === 'accuracy' ? 'Baseline accuracy' : 'Baseline R²', figure(baseline.score)],
          [`vs ${baseline.reference_label}`, figure(baseline.reference)],
          ['Rows used', baseline.rows.toLocaleString()],
          ['Held-out split', baseline.split],
        ]} />
      )}
      {target.numeric && <Histogram bins={target.numeric.histogram} label={`Distribution of ${target.column}`} />}
      {target.importance.length > 0 && (
        <>
          <Box component="span" sx={note}>Feature importance (random forest)</Box>
          <DistributionBars
            look="design"
            labelled
            bars={target.importance.slice(0, 8).map((f) => ({ key: f.feature, label: f.feature, value: Math.round(f.importance * 1000), tip: `${f.feature}: ${percent(f.importance)}` }))}
            ariaLabel={`Feature importance: ${target.importance.map((f) => `${f.feature} ${percent(f.importance)}`).join(', ')}`}
          />
        </>
      )}
      {target.warnings.map((w) => <Box key={w} component="span" sx={{ ...note, color: 'warning.main' }}>{`! ${w}`}</Box>)}
    </Panel>
  );
}

function ColumnsTable({ columns }) {
  return (
    <Panel variant="card" headerSx={cardHeadSx} title="Columns" actions={<Box component="span" sx={note}>{`${columns.length} columns`}</Box>}>
      <Box sx={{ overflowX: 'auto' }}>
        <Table size="small" aria-label="Columns">
          <TableHead>
            <TableRow>{['Column', 'Type', 'Missing', 'Distinct', 'Summary'].map((h) => <TableCell key={h} sx={{ ...cell, color: 'text.secondary' }}>{h}</TableCell>)}</TableRow>
          </TableHead>
          <TableBody>
            {columns.map((c) => {
              return (
                <TableRow key={c.name}>
                  <TableCell sx={cell}>{c.name}</TableCell>
                  <TableCell sx={cell}>{kindLabel(c.kind)}</TableCell>
                  <TableCell sx={cell}>{c.missing ? `${c.missing.toLocaleString()} (${percent(c.missing_share)})` : '—'}</TableCell>
                  <TableCell sx={cell}>{c.distinct.toLocaleString()}</TableCell>
                  <TableCell sx={cell}>{columnSummary(c)}</TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      </Box>
    </Panel>
  );
}

function Correlations({ correlations }) {
  if (!correlations.columns.length) return null;
  return (
    <Panel variant="card" headerSx={cardHeadSx} title="Correlations" actions={<Box component="span" sx={note}>{correlations.high_pairs ? `${correlations.high_pairs} pairs ≥ 0.95` : 'no pair ≥ 0.95'}</Box>}>
      <Box sx={{ display: 'flex', gap: '20px', flexWrap: 'wrap' }}>
        <Heatmap values={correlationShades(correlations.matrix)} cell={22}
                 cellTitle={(r, c) => `${correlations.columns[r]} × ${correlations.columns[c]}: ${correlations.matrix[r][c]}`} />
        <KeyValueList look="grid" labelWidth={170} rows={correlations.top_pairs.slice(0, 5).map((p) => [`${p.a} × ${p.b}`, p.value.toFixed(2)])} />
      </Box>
      {correlations.high_pairs > 0 && (
        <Box component="span" sx={{ ...note, color: 'warning.main' }}>
          {`! ${correlations.high_pairs} pair${correlations.high_pairs === 1 ? '' : 's'} with |r| ≥ 0.95: one column of each may be redundant.`}
        </Box>
      )}
    </Panel>
  );
}

function TimeSeries({ series }) {
  return (
    <Panel variant="card" headerSx={cardHeadSx} title="Time series" actions={<Box component="span" sx={note}>{`by ${series.time_column}`}</Box>}>
      <KeyValueList look="grid" labelWidth={140} rows={[
        ['Range', `${stamp(series.start)} to ${stamp(series.end)}`],
        ['Points', series.points.toLocaleString()],
        ['Step', stepLabel(series.median_step_seconds) ? `${stepLabel(series.median_step_seconds)}${series.irregular_share ? ` (${percent(series.irregular_share)} of steps differ)` : ''}` : '—'],
        ['Gaps', series.gaps
          ? `${series.gaps} (${series.missing_intervals.toLocaleString()} missing intervals, largest ${stepLabel(series.largest_gap_seconds)}${series.largest_gap_after ? ` after ${stamp(series.largest_gap_after)}` : ''})`
          : 'none'],
        ['Duplicate times', series.duplicate_timestamps || 'none'],
        ['Order', series.is_sorted ? 'sorted' : 'not sorted'],
        ['Unparseable times', series.unparseable || null],
      ]} />
      <Box sx={{ overflowX: 'auto' }}>
        <Table size="small" aria-label="Per-series statistics">
          <TableHead>
            <TableRow>{['Series', 'Trend', 'Seasonality', 'Stationarity (ADF)', 'Anomalies'].map((h) => <TableCell key={h} sx={{ ...cell, color: 'text.secondary' }}>{h}</TableCell>)}</TableRow>
          </TableHead>
          <TableBody>
            {series.series.map((s) => (
              <TableRow key={s.name}>
                <TableCell sx={cell}>{s.name}</TableCell>
                <TableCell sx={cell}>{trendLabel(s)}</TableCell>
                <TableCell sx={cell}>{seasonLabel(s, series.median_step_seconds)}</TableCell>
                <TableCell sx={cell} title={s.stationarity ? `statistic ${s.stationarity.statistic}, 5% critical value ${s.stationarity.critical_5pct}, ${s.stationarity.lags} lags` : ''}>{stationarityLabel(s.stationarity)}</TableCell>
                <TableCell sx={cell}>{s.anomalies || 'none'}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </Box>
      <Box component="span" sx={note}>
        Stationarity: augmented Dickey-Fuller at 5% (asymptotic critical value). Anomalies: points over 4 robust deviations from a rolling median.
      </Box>
    </Panel>
  );
}

function TextSummary({ text }) {
  const tokens = text.estimated_tokens;
  return (
    <>
      <Box sx={grid}>
        <Panel variant="card" headerSx={cardHeadSx} title="Records">
          <Figures items={[
            ['Records', text.records.toLocaleString()],
            ['Distinct', text.distinct.toLocaleString()],
            ['Exact duplicates', text.duplicates.toLocaleString()],
            ['Near-duplicates', `${text.near_duplicates.toLocaleString()}${text.near_duplicates_sampled ? '*' : ''}`],
          ]} />
          <KeyValueList look="grid" labelWidth={140} rows={[
            ['Text field', text.text_field],
            ['Fields', text.fields.map((f) => `${f.name} (${f.records.toLocaleString()})`).join(', ')],
            ['Characters', text.characters.median != null ? `median ${figure(text.characters.median)}, 95th percentile ${figure(text.characters.p95)}, longest ${figure(text.characters.max)}` : null],
            ['Words', text.words.median != null ? `median ${figure(text.words.median)}, longest ${figure(text.words.max)}` : null],
            ['Empty / no text', `${text.empty.toLocaleString()} / ${text.missing_text.toLocaleString()}`],
            ['Language', text.language_guess ? `${text.language_guess} (guess)` : '—'],
            ['Scripts', text.scripts.map((s) => `${s.script} ${percent(s.share)}`).join(', ')],
            ['Non-ASCII', percent(text.non_ascii_share)],
          ]} />
          {text.near_duplicates_sampled && <Box component="span" sx={note}>* only the first 5,000 distinct records were compared</Box>}
        </Panel>
        <Panel variant="card" headerSx={cardHeadSx} title="Length" actions={<Box component="span" sx={note}>estimated tokens per record</Box>}>
          <Figures items={[
            ['Total tokens', figure(tokens.total)],
            ['Median', figure(tokens.per_record.median)],
            ['95th percentile', figure(tokens.per_record.p95)],
            ['Longest', figure(tokens.per_record.max)],
          ]} />
          <Histogram bins={tokens.per_record.histogram} label="Estimated tokens per record" />
          <Box component="span" sx={note}>
            {`Over ${Object.keys(tokens.records_over).map((k) => `${k}: ${tokens.records_over[k]}`).join(' · ')} tokens. ${tokens.note}.`}
          </Box>
        </Panel>
      </Box>
      <Panel variant="card" headerSx={cardHeadSx} title="Vocabulary" actions={<Box component="span" sx={note}>{`${text.vocabulary.size.toLocaleString()} distinct words in ${text.vocabulary.words.toLocaleString()} (type-token ratio ${figure(text.vocabulary.type_token_ratio)})`}</Box>}>
        <DistributionBars
          look="design"
          labelled
          bars={text.vocabulary.top_terms.slice(0, 10).map((t) => ({ key: t.term, label: t.term, value: t.count, tip: `${t.term}: ${t.count.toLocaleString()}` }))}
          ariaLabel={`Most common words: ${text.vocabulary.top_terms.slice(0, 10).map((t) => t.term).join(', ')}`}
        />
      </Panel>
    </>
  );
}

export default function ProfilePanels({ profile, loading = false, error = null, datasetId, version, onTargetChange }) {
  if (error) return <Alert severity="warning">{`The profile could not be computed: ${error}`}</Alert>;
  if (!profile) return loading ? <Box component="span" sx={note}>Computing the profile…</Box> : null;
  const { table, text } = profile;
  const warnings = [...(table?.warnings || []), ...(text?.warnings || [])];
  return (
    <>
      {warnings.map((w) => <Alert key={w} severity="info">{w}</Alert>)}
      {text && <TextSummary text={text} />}
      {table && (
        <>
          <Panel variant="card" headerSx={cardHeadSx} title="Overview">
            <Figures items={[
              ['Rows', `${table.rows.toLocaleString()}${table.sampled ? ' (first rows)' : ''}`],
              ['Columns', table.columns.length],
              ['Duplicate rows', table.duplicate_rows.toLocaleString()],
              ['Columns with gaps', table.columns.filter((c) => c.missing).length],
              ['Constant columns', table.constant_columns.length],
            ]} />
            {table.constant_columns.length > 0 && <Box component="span" sx={note}>{`Constant: ${table.constant_columns.join(', ')}`}</Box>}
          </Panel>
          <Box sx={grid}>
            <TargetPicker key={`${datasetId}|${version}|${profile.target_setting?.column || ''}`} datasetId={datasetId} version={version}
                          columns={table.columns} setting={profile.target_setting} onChange={onTargetChange} />
            {table.target ? <TargetResults target={table.target} /> : <Correlations correlations={table.correlations} />}
          </Box>
          {table.time_series && <TimeSeries series={table.time_series} />}
          <ColumnsTable columns={table.columns} />
          {table.target && <Correlations correlations={table.correlations} />}
        </>
      )}
    </>
  );
}
