// Evaluation reports (d21 "Evaluation"): headline tiles with deltas against another version, per-class metrics,
// confusion matrix, slices, the hardest mistakes and the leakage check; export as PDF.
import { useCallback, useState } from 'react';
import {
  Alert, Box, Button, Link, Table, TableBody, TableCell, TableHead, TableRow, Typography,
} from '@mui/material';
import { alpha } from '@mui/material/styles';
import { Link as RouterLink, useNavigate, useParams } from 'react-router-dom';
import { objectPath, runLogsPath } from '../../navigation/objectRoutes';
import { Panel, SegmentedControl, StatTile, ToolbarActions, designTileSx } from '../../components/ui';
import { COMPACT_TABLE_SX, LIST_TABLE_SX, LIST_PANEL_BODY_SX } from '../../components/ui/tableStyles';
import PageHeading from '../../components/ui/PageHeading';
import ConfusionMatrix from '../../components/ui/ConfusionMatrix';
import SliceTable from '../../components/ui/SliceTable';
import { useApiData } from '../../hooks/useApiData';
import { usePagedList } from '../../hooks/usePagedList';
import LoadMore from '../../components/ui/LoadMore';
import { errorText, PLANNED_ACTION_TEXT } from '../../utils/plannedAction';
import { saveBlob } from '../../utils/download';
import { reportTitle } from '../../utils/artifactName';
import { formatDelta, formatMetric, keyLabel, metricNote } from '../../utils/metricFormat';
import { getReport, listReports, reportPdf } from './api';
import SampleThumb from './SampleThumb';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { ShareOutlined } from '@mui/icons-material';

// Where the model is stored, in the Artifacts column view.
const modelHref = (uri) => `/dashboard?${new URLSearchParams({ tab: 'artifacts', category: 'model', artifact: uri })}`;
const shortDate = (iso) => new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' });
const singular = (unit) => String(unit || 'samples').replace(/s$/, '');

const tileValue = (t) => {
  const digits = t.decimals ?? 3;
  return t.unit ? `${formatMetric(t.value, digits)} ${t.unit}` : formatMetric(t.value, digits);
};

// A difference against the baseline: better is success, worse is warning; "(better)" marks a drop that is good.
const TileDelta = ({ tile, vs }) => {
  const better = tile.higher_is_better ? tile.delta > 0 : tile.delta < 0;
  const text = `${formatDelta(tile.delta, tile.decimals ?? 3)}${tile.unit ? ` ${tile.unit}` : ''} ${vs}`;
  return (
    <Box component="span" sx={{ color: tile.delta === 0 ? 'text.secondary' : better ? 'success.main' : 'warning.main' }}>
      {!tile.higher_is_better && better ? `${text} (better)` : text}
    </Box>
  );
};

// "All 80" opens the stored report (every mistake is in it) in the Artifacts column view, as in the design.
const artifactsHref = (uri) => `/dashboard?${new URLSearchParams({ tab: 'artifacts', category: 'report', artifact: uri })}`;


const PerClass = ({ rows, insights }) => (
  <>
    <Table size="small" aria-label="Per class" sx={COMPACT_TABLE_SX}>
      <TableHead>
        <TableRow>
          <TableCell>Class</TableCell>
          <TableCell align="right">Support</TableCell>
          <TableCell align="right">Precision</TableCell>
          <TableCell align="right">Recall</TableCell>
          <TableCell sx={{ width: '34%' }}>F1</TableCell>
        </TableRow>
      </TableHead>
      <TableBody>
        {rows.map((c) => (
          <TableRow key={c.name}>
            <TableCell>{c.name}</TableCell>
            <TableCell align="right">{c.support.toLocaleString()}</TableCell>
            <TableCell align="right">{c.precision.toFixed(2)}</TableCell>
            <TableCell align="right">{c.recall.toFixed(2)}</TableCell>
            <TableCell>
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                <Box sx={{ flexGrow: 1, height: 8, borderRadius: 4, bgcolor: 'gridline' }}>
                  <Box sx={{ width: `${Math.round(c.f1 * 100)}%`, height: 8, borderRadius: 4, bgcolor: 'primary.main' }} />
                </Box>
                <Box component="span" sx={{ width: 34, textAlign: 'right', fontVariantNumeric: 'tabular-nums' }}>{c.f1.toFixed(2)}</Box>
              </Box>
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
    {insights.map((line) => <Box key={line} component="span" sx={{ fontSize: 11, color: 'text.secondary' }}>{line}</Box>)}
  </>
);

// What a text model answered, beside the right answer where there is one.
const TextOutputs = ({ outputs }) => (
  <Table size="small" aria-label="Sample outputs" sx={COMPACT_TABLE_SX}>
    <TableHead>
      <TableRow>
        <TableCell sx={{ width: '34%' }}>Input</TableCell>
        <TableCell>Expected</TableCell>
        <TableCell>Output</TableCell>
        <TableCell align="right">Exact</TableCell>
      </TableRow>
    </TableHead>
    <TableBody>
      {outputs.map((o, i) => (
        <TableRow key={`${i}-${o.input}`} sx={{ '& td': { whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' } }}>
          <TableCell>{o.input}</TableCell>
          <TableCell>{o.expected.join('\n') || '—'}</TableCell>
          <TableCell>{o.output}</TableCell>
          <TableCell align="right" sx={{ color: o.correct === false ? 'warning.main' : 'text.secondary' }}>
            {o.correct === null || o.correct === undefined ? '—' : (o.correct ? 'Yes' : 'No')}
          </TableCell>
        </TableRow>
      ))}
    </TableBody>
  </Table>
);

const LeakageNote = ({ check, unit }) => {
  const one = singular(unit);
  const text = {
    passed: `Leakage check passed: no test ${one} is a near-duplicate of a training ${one}.`,
    failed: `Leakage check failed: ${check.duplicates} test ${unit || 'samples'} are near-duplicates of training ${unit || 'samples'}.`,
    not_run: 'Leakage check not run for this report.',
  }[check.status];
  const tone = check.status === 'failed' ? 'warning' : 'info';
  return (
    <Box title={check.method} sx={(t) => ({
      p: '9px 12px', borderRadius: '8px', fontSize: 12, lineHeight: 1.45,
      bgcolor: tone === 'info' ? 'background.tint' : alpha(t.palette[tone].main, 0.09), color: `${tone}.main`,
    })}>
      {text}
    </Box>
  );
};

// What a model got right and wrong on its test data: classes, sample outputs, slices, mistakes and the leakage check.
function ModelResults({ data, labels, unit }) {
  const [matrixMode, setMatrixMode] = useState('counts');
  const navigate = useNavigate();
  const cm = data.confusion_matrix;
  const shortName = Object.fromEntries((cm?.labels || []).map((l, i) => [l, cm.short_labels?.[i] || l]));
  return (
    <>
      {data.text_outputs?.length ? (
        <Panel variant="card" title="Sample outputs" sx={{ pb: '8px' }}><TextOutputs outputs={data.text_outputs} /></Panel>
      ) : (
        <Box sx={{ display: 'grid', gap: '14px', gridTemplateColumns: { xs: '1fr', lg: 'minmax(0, 1.15fr) minmax(0, 1fr)' } }}>
          <Panel variant="card" title="Per class" sx={{ pb: '8px' }}>
            {data.per_class.length
              ? <PerClass rows={data.per_class} insights={data.insights} />
              : <Typography variant="body2" sx={{
              color: "text.secondary"
            }}>Per-class metrics apply to classifiers only.</Typography>}
          </Panel>
          <Panel variant="card"
            title="Confusion matrix"
            actions={cm && (
              <SegmentedControl variant="pill" ariaLabel="Matrix values" value={matrixMode} onChange={setMatrixMode}
                                options={[{ id: 'counts', label: 'Counts' }, { id: 'rows', label: 'Row %' }]} />
            )}
          >
            {cm
              ? <ConfusionMatrix labels={cm.labels} matrix={cm.matrix} shortLabels={cm.short_labels} showToggle={false}
                                 mode={matrixMode} onModeChange={setMatrixMode} scale="steps" cellHeight={34} labelWidth={70}
                                 caption="Rows: true class · columns: predicted" />
              : <Typography variant="body2" sx={{
              color: "text.secondary"
            }}>No confusion matrix for this task.</Typography>}
          </Panel>
        </Box>
      )}

      <Box sx={{ display: 'grid', gap: '14px', gridTemplateColumns: { xs: '1fr', lg: 'minmax(0, 1fr) minmax(0, 1fr)' } }}>
        <Panel variant="card" title="Slices" sx={{ pb: '8px' }}>
          <SliceTable slices={data.slices} labels={labels} metrics={Object.keys(data.slices[0]?.metrics || {}).slice(0, 1)}
                      statusAs="delta" samplesLabel={keyLabel(unit)} sx={COMPACT_TABLE_SX} />
        </Panel>
        <Panel variant="card"
          title="Hardest mistakes"
          actions={data.mistakes_total > 0 && (
            <Link component="button" sx={{ fontSize: 12, color: 'primary.dark', lineHeight: 'normal' }} underline="none" onClick={() => navigate(artifactsHref(data.report_uri))}>{`All ${data.mistakes_total}`}</Link>
          )}
        >
          <Box sx={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
            {data.mistakes_preview.map((m) => {
              const pair = `${shortName[m.true_class] || m.true_class} → ${shortName[m.predicted_class] || m.predicted_class}`;
              return (
                <Box key={m.sample_id} sx={{ display: 'flex', flexDirection: 'column', gap: '3px', width: 92 }}>
                  <SampleThumb url={m.image_url} alt={m.file || m.sample_id} size={92} />
                  <Typography sx={{ fontSize: 11, lineHeight: 'normal' }} title={`${m.true_class} → ${m.predicted_class}`}>{pair}</Typography>
                  <Typography variant="caption" sx={{ lineHeight: 'normal' }}>{`p = ${m.confidence.toFixed(2)}`}</Typography>
                </Box>
              );
            })}
          </Box>
          {data.leakage_check && <LeakageNote check={data.leakage_check} unit={unit} />}
        </Panel>
      </Box>
    </>
  );
}

function Report({ reportId }) {
  const [compare, setCompare] = useState('previous_version');
  const [notice, setNotice] = useState(null);
  const navigate = useNavigate();
  const loader = useCallback(() => getReport(reportId, compare || undefined), [reportId, compare]);
  const { data, error } = useApiData(loader);

  const exportPdf = async () => {
    try {
      saveBlob(await reportPdf(reportId), `evaluation-${reportId}.pdf`);
    } catch (err) {
      setNotice(err?.httpStatus === 501 ? { severity: 'info', text: PLANNED_ACTION_TEXT } : { severity: 'error', text: errorText(err) });
    }
  };
  const share = () => {
    navigator.clipboard?.writeText(window.location.href);
    setNotice({ severity: 'success', text: 'Link to this report copied.' });
  };

  const toolbar = (
    <ToolbarActions>
      <SegmentedControl
        variant="pill"
        ariaLabel="Compare with"
        value={compare}
        onChange={setCompare}
        options={[
          { id: '', label: 'This model' },
          { id: 'previous_version', label: data?.baseline?.model_version ? `vs v${data.baseline.model_version}` : 'vs previous' },
        ]}
      />
      {data?.summary?.execution_id && (
        <Button size="small" variant="outlined" title="The log of the run step that evaluated it" onClick={() => navigate(runLogsPath(data.summary.execution_id, data.summary.node_id))}>Logs</Button>
      )}
      <Button size="small" variant="outlined" onClick={exportPdf}>Export PDF</Button>
      <ActionButton icon={ShareOutlined} label="Share…" onClick={share}/>
    </ToolbarActions>
  );
  if (error) return <>{toolbar}<Alert severity="error">{error}</Alert></>;
  if (!data) return toolbar;
  const s = data.summary;
  const unit = s.sample_unit || 'samples';
  const policy = s.task === 'policy'; // played in an environment: results per condition, no classes or mistakes
  const vs = data.baseline?.model_version ? `vs v${data.baseline.model_version}` : policy ? 'vs previous' : 'vs baseline';
  const labels = Object.fromEntries((data.tiles || []).map((t) => [t.key, t.label]));

  return (
    // The design's content padding is 16 px at the top, 2 px less than the shell's.
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px', minWidth: 0, mt: '-2px', lineHeight: 'normal' }}>
      {toolbar}
      <PageHeading
        title={`Evaluation report · ${reportTitle(s)}`}
        subtitle={[policy ? `Played in ${s.dataset_name}` : `${keyLabel(s.split)} split of ${s.dataset_name}`, `${s.samples.toLocaleString()} ${unit}`,
          s.run_number ? `run #${s.run_number}` : null, shortDate(s.created_at)].filter(Boolean).join(' · ')}
      />
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}

      <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: '10px' }}>
        {Object.entries(s.headline || {}).filter(([k]) => !labels[k]).map(([k, v]) => (
          <StatTile key={k} sx={designTileSx} label={s.headline_labels?.[k] || keyLabel(k)} value={formatMetric(v)}
                    hint={compare && typeof data.baseline?.headline?.[k] === 'number' ? `${formatDelta(v - data.baseline.headline[k])} ${vs}` : null} />
        ))}
        {data.tiles.map((t) => (
          <StatTile
            key={t.key}
            sx={designTileSx}
            label={t.context ? `${t.label}, ${t.context}` : t.label}
            value={tileValue(t)}
            hint={t.delta !== null && t.delta !== undefined && compare ? <TileDelta tile={t} vs={vs} /> : metricNote(t.key, t.value) || null}
          />
        ))}
      </Box>

      {policy ? (
        <Panel variant="card" title="By condition" sx={{ pb: '8px' }}
               actions={<Link component={RouterLink} to={objectPath({ kind: 'run', id: s.execution_id })} underline="none" sx={{ fontSize: 12, color: 'primary.dark' }}>Charts and replay in the run</Link>}>
          <SliceTable slices={data.slices} labels={labels} sliceLabel="Condition" statusAs="delta" samplesLabel="Episodes" sx={COMPACT_TABLE_SX} />
        </Panel>
      ) : <ModelResults data={data} labels={labels} unit={unit} />}
    </Box>
  );
}

// The list of reports (newest first): one row per evaluation, with the headline metrics; a row opens its report.
function ReportList({ reports, more }) {
  const navigate = useNavigate();
  return (
    <Panel title="Evaluations" bodySx={LIST_PANEL_BODY_SX}>
      <Table size="small" aria-label="Evaluations" sx={LIST_TABLE_SX}>
        <TableHead>
          <TableRow>
            <TableCell>Model</TableCell>
            <TableCell>Location</TableCell>
            <TableCell>Tested on</TableCell>
            <TableCell>Split</TableCell>
            <TableCell align="right">Samples</TableCell>
            <TableCell>Headline</TableCell>
            <TableCell>Run</TableCell>
            <TableCell>Date</TableCell>
          </TableRow>
        </TableHead>
        <TableBody>
          {reports.map((r) => (
            <TableRow
              key={r.report_id} hover tabIndex={0} role="link" aria-label={`Open the evaluation of ${reportTitle(r)}`}
              onClick={() => navigate(`/evaluation/${encodeURIComponent(r.report_id)}`)}
              onKeyDown={(e) => { if (e.key === 'Enter') navigate(`/evaluation/${encodeURIComponent(r.report_id)}`); }}
              sx={{ cursor: 'pointer' }}
            >
              <TableCell title={r.model_uri}>{reportTitle(r)}</TableCell>
              <TableCell>
                <Link component={RouterLink} to={modelHref(r.model_uri)} onClick={(e) => e.stopPropagation()} onKeyDown={(e) => e.stopPropagation()}
                      title={`Open ${r.model_uri} in Artifacts`} aria-label={`Open the model of ${reportTitle(r)} in Artifacts`}>Open</Link>
              </TableCell>
              <TableCell>{r.dataset_name}</TableCell>
              <TableCell>{r.split}</TableCell>
              <TableCell align="right">{r.samples.toLocaleString()}</TableCell>
              <TableCell>
                {Object.entries(r.headline || {}).map(([k, v]) => `${r.headline_labels?.[k] || keyLabel(k)} ${formatMetric(v, 3)}`).join(' · ')}
              </TableCell>
              <TableCell>{r.run_number ? `Run #${r.run_number}` : '—'}</TableCell>
              <TableCell>{shortDate(r.created_at)}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      {more && <LoadMore onMore={more.onMore} busy={more.busy} />}
    </Panel>
  );
}

// Evaluations are listed 50 at a time; the page's cursor is what the backend gave for the next one.
const loadReportsPage = (cursor) => listReports(cursor ? { cursor } : {}).then((page) => ({ items: page.items, next: page.next_cursor }));
const idOfReport = (r) => r.report_id;

// /evaluation lists the evaluations; /evaluation/:reportId opens one (links from Models and Runs come here).
export default function Evaluation() {
  const { reportId } = useParams();
  const list = usePagedList(loadReportsPage, 'evaluation|reports', idOfReport);
  const reports = list.data || [];

  return (
    <Box sx={{ minWidth: 0 }}>
      {list.error && !reportId && <Alert severity="error">{list.error}</Alert>}
      {reportId && <Report key={reportId} reportId={reportId} />}
      {!reportId && list.loading && <Typography variant="body2" sx={{
        color: "text.secondary"
      }}>Loading evaluations…</Typography>}
      {!reportId && !list.loading && !list.error && !reports.length && (
        <Typography variant="body2" sx={{
          color: "text.secondary"
        }}>
          No evaluation reports yet. Add an Evaluate step to a pipeline to create one.
        </Typography>
      )}
      {!reportId && reports.length > 0 && <ReportList reports={reports} more={list.more} />}
    </Box>
  );
}
