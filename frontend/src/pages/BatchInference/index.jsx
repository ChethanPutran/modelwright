// Batch inference (d21 "BatchInference"): batch jobs, a job's live progress, throughput, failures, predicted-class
// histogram and first prediction rows; new job, pause, stop and download the predictions.
import { useCallback, useEffect, useState } from 'react';
import {
  Alert, Box, Button, Table, TableBody, TableCell, TableHead, TableRow, Typography,
} from '@mui/material';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { runLogsPath } from '../../navigation/objectRoutes';
import { Dot as DesignDot, Panel, StatTile, ToolbarActions, designTileSx } from '../../components/ui';
import { COMPACT_TABLE_SX } from '../../components/ui/tableStyles';
import MasterList from '../../components/ui/MasterList';
import PageHeading from '../../components/ui/PageHeading';
import BarChart from '../../components/ui/BarChart';
import { MONO_STACK } from '../../components/Theme';
import { TONE_COLOR, statusLabel, statusTone } from '../../components/ui/status';
import { useApiData } from '../../hooks/useApiData';
import { errorText } from '../../utils/plannedAction';
import useConfirm from '../../components/ui/useConfirm';
import { saveBlob } from '../../utils/download';
import { controlJob, deleteBatchJob, downloadArtifact, getBatchSummary, listBatchJobs, listPredictions } from './api';
import NewBatchJobDialog from './NewBatchJobDialog';
import Can from '../../components/ui/Can.jsx';
import RenameJobDialog from './RenameJobDialog';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined, DriveFileRenameOutline } from '@mui/icons-material';

const POLL_MS = 3000;
const LIVE = ['running', 'paused', 'pending'];
const fileName = (uri) => String(uri || '').split('/').pop();
// "Running · 68%", "Completed · 1,204 rows", "Failed · model not found".
const jobLine = (j) => {
  if (j.status === 'failed') return `Failed${j.error_summary ? ` · ${j.error_summary}` : ''}`;
  if (j.status === 'completed') return `Completed · ${j.rows_written.toLocaleString('en-US')} rows`;
  return `${statusLabel(j.status)} · ${Math.round(j.progress || 0)}%`;
};
// "≈ 25 s", "≈ 4 min", "≈ 1 h 5 min".
const etaText = (seconds) => {
  const s = Math.round(seconds);
  if (s < 60) return `≈ ${s} s`;
  const m = Math.round(s / 60);
  return m < 60 ? `≈ ${m} min` : `≈ ${Math.floor(m / 60)} h${m % 60 ? ` ${m % 60} min` : ''}`;
};

const Dot = ({ status }) => <DesignDot color={TONE_COLOR[statusTone(status)]} />;

function useLiveReload(live, reload) {
  useEffect(() => {
    if (!live) return undefined;
    const timer = setInterval(reload, POLL_MS);
    return () => clearInterval(timer);
  }, [live, reload]);
}

const Predictions = ({ rows, summary }) => {
  const lm = rows.some((r) => r.completion);
  const low = summary.low_confidence_threshold;
  return (
    <>
      <Table size="small" aria-label="Predictions" sx={COMPACT_TABLE_SX}>
        <TableHead>
          <TableRow>
            <TableCell>{summary.unit === 'images' ? 'File' : 'Row'}</TableCell>
            <TableCell>{lm ? 'Completion' : 'Predicted'}</TableCell>
            {!lm && <TableCell align="right">Confidence</TableCell>}
          </TableRow>
        </TableHead>
        <TableBody>
          {rows.map((r) => (
            <TableRow key={r.key}>
              <TableCell sx={{ '&&': { fontFamily: MONO_STACK, fontSize: 12, lineHeight: 1.55 } }}>{r.key}</TableCell>
              <TableCell sx={{ maxWidth: 320, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {lm ? r.completion : String(r.predicted ?? '—')}
              </TableCell>
              {!lm && (
                <TableCell align="right" sx={{ fontVariantNumeric: 'tabular-nums', color: low && r.confidence < low ? 'warning.main' : 'text.primary' }}>
                  {typeof r.confidence === 'number' ? r.confidence.toFixed(2) : '—'}
                </TableCell>
              )}
            </TableRow>
          ))}
        </TableBody>
      </Table>
      {low !== null && low !== undefined && !lm && (
        <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>
          {`Confidence under ${low.toFixed(2)} is shown in orange; ${summary.low_confidence_rows.toLocaleString('en-US')} rows so far.`}
        </Box>
      )}
    </>
  );
};

function JobDetail({ jobId, onChanged, onDeleted }) {
  const navigate = useNavigate();
  const [confirm, confirmDialog] = useConfirm();
  const [notice, setNotice] = useState(null);
  const [renaming, setRenaming] = useState(false);
  const summaryLoader = useCallback(() => getBatchSummary(jobId), [jobId]);
  const rowsLoader = useCallback(() => listPredictions(jobId, { limit: 7 }), [jobId]);
  const summary = useApiData(summaryLoader);
  const rows = useApiData(rowsLoader);
  const s = summary.data;
  const live = Boolean(s && LIVE.includes(s.status));
  useLiveReload(live, summary.reload);
  useLiveReload(live, rows.reload);

  const act = async (action) => {
    try {
      await controlJob(jobId, action);
      summary.reload();
      onChanged();
    } catch (err) {
      setNotice(errorText(err));
    }
  };
  const remove = async () => {
    const ok = await confirm({
      title: 'Delete this batch job?',
      message: 'It is removed from the list. The run stays in Pipeline Runs and the predictions file stays on disk.',
      confirmLabel: 'Delete', destructive: true,
    });
    if (!ok) return;
    try {
      await deleteBatchJob(jobId);
      onDeleted();
    } catch (err) {
      setNotice(errorText(err));
    }
  };
  const download = async () => {
    try {
      saveBlob(await downloadArtifact(s.predictions_uri), fileName(s.predictions_uri) || 'predictions.jsonl');
    } catch (err) {
      setNotice(errorText(err));
    }
  };

  const running = s?.status === 'running';
  const toolbar = (
    <ToolbarActions>
      {s?.execution_id && (
        <Button variant="outlined" title="The log of the run step that ran this job" onClick={() => navigate(runLogsPath(s.execution_id, s.node_id))}>Logs</Button>
      )}
      {s && <Can action="write" what="rename a batch job"><ActionButton icon={DriveFileRenameOutline} label="Rename…" onClick={() => setRenaming(true)}/></Can>}
      {s && (running || s.status === 'paused') && (
        <>
          <Can action="write" what="control a batch job"><Button variant="outlined" onClick={() => act(running ? 'pause' : 'resume')}>{running ? 'Pause' : 'Resume'}</Button></Can>
          <Can action="write" what="control a batch job"><Button variant="outlined" sx={{ color: 'error.main' }} onClick={() => act('stop')}>Stop</Button></Can>
        </>
      )}
      {s && !running && s.status !== 'paused' && s.status !== 'pending' && (
        <Can action="write" what="delete a batch job"><ActionButton icon={DeleteOutlineOutlined} label="Delete…" color="error" onClick={remove}/></Can>
      )}
      {confirmDialog}
      {renaming && <RenameJobDialog jobId={jobId} name={s.name} onClose={() => setRenaming(false)} onDone={() => { setRenaming(false); summary.reload(); onChanged(); }} />}
    </ToolbarActions>
  );
  if (summary.error) return <>{toolbar}<Alert severity="error">{summary.error}</Alert></>;
  if (!s) return toolbar;
  const model = s.model_name ? `${s.model_name}${s.model_version ? ` v${s.model_version}` : ''}` : fileName(s.model_uri);
  const classes = s.class_counts || [];
  const most = Math.max(0, ...classes.map((c) => c.count));
  const unitShort = s.unit === 'images' ? 'img' : s.unit;
  const shown = rows.data?.items || [];

  return (
    // The design's content padding is 16 px at the top, 2 px less than the shell's.
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px', minWidth: 0, mt: '-2px', lineHeight: 'normal' }}>
      {toolbar}
      <PageHeading
        title={`${model} → ${s.dataset_name}`}
        subtitle={[s.name, s.total != null && `${s.total.toLocaleString('en-US')} ${s.unit}`, `batch size ${s.batch_size}`, s.runtime_label]
          .filter(Boolean).join(' · ')}
      />
      {notice && <Alert severity="error" onClose={() => setNotice(null)}>{notice}</Alert>}
      {s.error && <Alert severity="error">{s.error}</Alert>}

      <Panel variant="card">
        <Box sx={{ display: 'flex', alignItems: 'center', gap: '10px', fontSize: 12 }}>
          <span><Dot status={s.status} />{statusLabel(s.status)}</span>
          <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>
            {s.total != null ? `${s.processed.toLocaleString('en-US')} of ${s.total.toLocaleString('en-US')} ${s.unit}` : `${s.processed.toLocaleString('en-US')} ${s.unit}`}
          </Box>
          <Box sx={{ flexGrow: 1 }} />
          <Box component="span" sx={{ fontWeight: 600 }}>{`${Math.round(s.progress)}%`}</Box>
        </Box>
        <Box role="progressbar" aria-valuenow={Math.round(s.progress)} aria-valuemin={0} aria-valuemax={100}
             sx={{ height: 8, borderRadius: '4px', bgcolor: 'divider' }}>
          <Box sx={{ width: `${s.progress}%`, height: 8, borderRadius: '4px', bgcolor: 'primary.main' }} />
        </Box>
        <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: '10px' }}>
          <StatTile sx={designTileSx} label="Throughput"
                    value={s.rows_per_second !== null && s.rows_per_second !== undefined ? `${s.rows_per_second} ${unitShort}/s` : '—'} />
          <StatTile sx={designTileSx} label="Time left" value={typeof s.eta_seconds === 'number' ? etaText(s.eta_seconds) : '—'} />
          <StatTile sx={designTileSx} label="Failed inputs" value={s.failed_inputs.toLocaleString('en-US')} hint={s.failed_reason} />
          <StatTile sx={designTileSx} label="Output" value={fileName(s.predictions_uri) || '—'} valueSx={{ fontSize: 14, py: '4px' }}
                    hint="appended as batches finish" />
        </Box>
      </Panel>

      <Box sx={{ display: 'grid', gap: '14px', gridTemplateColumns: { xs: '1fr', lg: 'minmax(0, 0.9fr) minmax(0, 1.1fr)' } }}>
        <Panel variant="card" title="Predicted classes so far"
                     actions={<Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>{`${classes.reduce((a, c) => a + c.count, 0).toLocaleString('en-US')} predictions`}</Box>}>
          {classes.length
            ? <BarChart categories={classes.map((c) => c.short_label || c.label)}
                        series={[{ label: 'Predictions', color: 'primary.main', values: classes.map((c) => c.count) }]}
                        width={380} vbHeight={200} height={200} bottomPad={30} baseline={[20, 370]} slot={70} firstCenter={50}
                        barWidth={44} rx={4} unitPx={most ? 140 / most : 0} labelY={186}
                        valueLabels={classes.map((c) => c.count.toLocaleString('en-US'))}
                        ariaLabel={`Predicted class counts: ${classes.map((c) => `${c.label} ${c.count.toLocaleString('en-US')}`).join(', ')}`} />
            : <Typography variant="body2" sx={{
            color: "text.secondary"
          }}>No class histogram for regression or language models.</Typography>}
        </Panel>
        <Panel variant="card" sx={{ pb: '8px' }} title={(
          <>
            {fileName(s.predictions_uri) || 'Predictions'}
            <Box component="span" sx={{ ml: '8px', fontSize: 12, fontWeight: 400, color: 'text.secondary' }}>
              {`first ${shown.length} ${shown.length === 1 ? 'row' : 'rows'}`}
            </Box>
          </>
        )}>
          {rows.error && <Typography variant="body2" sx={{
            color: "error.main"
          }}>{rows.error}</Typography>}
          {rows.data && <Predictions rows={shown} summary={s} />}
        </Panel>
      </Box>

      <Box sx={{ display: 'flex', gap: 1 }}>
        <Button variant="contained" disabled={!s.predictions_uri} onClick={download}>Download Predictions</Button>
        <Button variant="outlined" onClick={() => navigate('/dashboard?tab=artifacts')}>Open in Artifacts</Button>
      </Box>
    </Box>
  );
}

export default function BatchInference() {
  const [params, setParams] = useSearchParams();
  const [creating, setCreating] = useState(false);
  const list = useApiData(listBatchJobs);
  const jobs = list.data?.items || [];
  const selected = params.get('job') || jobs[0]?.job_id || null;
  const select = (id) => setParams((p) => { const next = new URLSearchParams(p); next.set('job', id); return next; });

  return (
    <Box sx={{ minWidth: 0 }}>
      <MasterList
        title="Batch jobs"
        wrapPrimary
        loading={list.loading}
        actions={(
          <Can action="write" what="start a batch job"><Button variant="outlined" sx={{ height: 24, minHeight: 24, fontSize: 12, px: '8px' }} onClick={() => setCreating(true)}>
            New batch job…
          </Button></Can>
        )}
        items={jobs.map((j) => ({
          id: j.job_id,
          primary: `${j.name} · ${j.dataset_name}`,
          secondary: <><Dot status={j.status} />{jobLine(j)}</>,
        }))}
        selectedId={selected}
        onSelect={select}
        empty="No batch jobs yet. Start one with New batch job…"
      />
      {list.error && <Alert severity="error">{list.error}</Alert>}
      {selected && <JobDetail key={selected} jobId={selected} onChanged={list.reload}
                                onDeleted={() => { setParams((p) => { const next = new URLSearchParams(p); next.delete('job'); return next; }); list.reload(); }} />}
      <NewBatchJobDialog open={creating} onClose={() => setCreating(false)}
                         onCreated={(id) => { setCreating(false); list.reload(); select(id); }} />
    </Box>
  );
}
