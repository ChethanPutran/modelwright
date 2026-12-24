// The Logs screen (d21 "Logs", /dashboard?tab=logs&run=<id>): a run's structured log per step, with a level filter, search with
// match navigation, live follow, wrapping and download. Served by the run log endpoints of api/routes/pipeline.py.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { Alert, Box, Button, ButtonBase, LinearProgress, Typography } from '@mui/material';
import { ToggleSwitch, fullBleedSx } from '../../../components/ui';
import PageHeading from '../../../components/ui/PageHeading';
import SegmentedControl from '../../../components/ui/SegmentedControl';
import ToolbarSearch from '../../../components/ui/ToolbarSearch';
import useApiData from '../../../hooks/useApiData';
import { LIVE_RUN_STATES } from '../../../hooks/usePipelineRuns';
import { downloadLogs, getLogSummary, listRuns, searchLogs } from '../api';
import LogStepList from './LogStepList';
import LogLines from './LogLines';
import useLogEntries from './useLogEntries';
import ActionButton from '../../../components/ui/ActionButton.jsx';
import { FileDownloadOutlined } from '@mui/icons-material';

// Values of the API's `levels` parameter (api/run_logs.py LogLevel); the labels are the screen's.
const LEVELS = [
  { id: '', label: 'All' },
  { id: 'info', label: 'Info' },
  { id: 'warning', label: 'Warning' },
  { id: 'error', label: 'Error' },
];
const REFRESH_MS = 5000;

const plural = (n, word) => `${n.toLocaleString('en-US')} ${word}${n === 1 ? '' : 's'}`;
const lab = { fontSize: 11, color: 'text.secondary' };
const arrowSx = { ...lab, font: 'inherit', fontSize: 11, minWidth: 0, px: '1px' };

export default function LogsView({ executionId }) {
  const loadRuns = useCallback(() => listRuns(50), []);
  const runs = useApiData(loadRuns);
  const runList = useMemo(() => runs.data || [], [runs.data]);
  const [params] = useSearchParams();
  const [picked, setPicked] = useState({ runId: null, nodeId: undefined });
  const runId = params.get('run') || executionId || runList[0]?.execution_id || null;
  const run = runList.find((r) => r.execution_id === runId) || null;
  // The step shown: the one picked, else the one the link named (?step=, on that run), else the running step (the whole
  // run when none is running).
  const runningStep = run?.steps?.find((st) => st.status === 'running')?.node_id || null;
  const linkedStep = params.get('run') === runId ? params.get('step') : null;
  const nodeId = picked.runId === runId && picked.nodeId !== undefined ? picked.nodeId : linkedStep || runningStep;
  const live = LIVE_RUN_STATES.has(run?.status);

  const [level, setLevel] = useState('');
  const [followChoice, setFollowChoice] = useState(null);
  const follow = followChoice ?? live;
  const [wrap, setWrap] = useState(false);
  const [query, setQuery] = useState('');
  const [q, setQ] = useState('');
  const [match, setMatch] = useState({ key: null, index: 0 });
  const [jumpTo, setJumpTo] = useState(null);
  const [downloadError, setDownloadError] = useState(null);
  const boxRef = useRef(null);

  useEffect(() => {
    const t = setTimeout(() => setQ(query.trim().length >= 2 ? query.trim() : ''), 300);
    return () => clearTimeout(t);
  }, [query]);

  const loadSummary = useCallback(() => (runId ? getLogSummary(runId) : Promise.resolve([])), [runId]);
  const summary = useApiData(loadSummary);
  const { reload: reloadRuns } = runs;
  const { reload: reloadSummary } = summary;
  useEffect(() => {
    if (!follow) return undefined;
    const t = setInterval(() => { reloadRuns(); reloadSummary(); }, REFRESH_MS);
    return () => clearInterval(t);
  }, [follow, reloadRuns, reloadSummary]);

  const counts = useMemo(() => Object.fromEntries((summary.data || []).map((s) => [s.node_id, s])), [summary.data]);
  const entries = useLogEntries(runId, nodeId, level, { follow: follow && !jumpTo, jumpTo });

  const search = useApiData(
    () => (runId && q ? searchLogs(runId, q, { nodeId, levels: level }) : null),
    `search|${runId}|${q}|${nodeId}|${level}`,
  );
  const matchLines = useMemo(() => search.data?.lines || [], [search.data]);
  const matchIndex = match.key === search.data ? match.index : 0;
  const currentLine = matchLines.length ? matchLines[Math.min(matchIndex, matchLines.length - 1)] : null;
  const matchSet = useMemo(() => new Set(matchLines), [matchLines]);

  const goTo = (index) => {
    const next = (index + matchLines.length) % matchLines.length;
    setMatch({ key: search.data, index: next });
    const line = matchLines[next];
    if (!entries.items.some((l) => l.line === line)) setJumpTo(line);
  };

  // Keep the current match in view; while following without a match, stay at the bottom.
  useEffect(() => {
    if (currentLine != null) {
      document.getElementById(`log-line-${currentLine}`)?.scrollIntoView({ block: 'center' });
    } else if (follow && boxRef.current) {
      boxRef.current.scrollTop = boxRef.current.scrollHeight;
    }
  }, [currentLine, entries.items, follow]);

  const pickStep = (id) => { setPicked({ runId, nodeId: id }); setJumpTo(null); };
  const stepName = (id) => run?.steps?.find((s) => s.node_id === id)?.name || id;

  // The footer counts the whole run (each step's count is in the list pane).
  const shown = Object.values(counts).reduce(
    (sum, c) => ({ lines: sum.lines + c.lines, warnings: sum.warnings + c.warnings, errors: sum.errors + c.errors }),
    { lines: 0, warnings: 0, errors: 0 },
  );

  const download = async () => {
    setDownloadError(null);
    try {
      await downloadLogs(runId, nodeId);
    } catch (err) {
      setDownloadError(err?.detail || err?.message || 'Download failed');
    }
  };

  const stepOptions = [{ id: '', label: 'All steps' }, ...(run?.steps || []).map((st) => ({ id: st.node_id, label: st.name }))];
  const lineCount = search.data ? `${matchLines.length ? matchIndex + 1 : 0} of ${matchLines.length}${search.data.truncated ? '+' : ''}` : null;

  return (
    <Box sx={{ ...fullBleedSx, flexDirection: 'column' }}>
      <PageHeading
        untitled
        back={{ to: runId ? `/dashboard?tab=runs&run=${encodeURIComponent(runId)}` : '/dashboard?tab=runs', label: run?.run_number ? `Run #${run.run_number}` : 'Runs' }}
        beside={(
          <Box sx={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <Box component="select" aria-label="Step" value={nodeId || ''} onChange={(e) => pickStep(e.target.value || null)} disabled={!run}
                 sx={{ height: 28, border: 1, borderColor: 'line.frame', borderRadius: '6px', font: 'inherit', fontSize: 12, px: '6px', color: 'text.primary', bgcolor: 'background.paper' }}>
              {stepOptions.map((o) => <option key={o.id} value={o.id}>{`Step: ${o.label}`}</option>)}
            </Box>
            <SegmentedControl variant="pill" ariaLabel="Level" value={level} onChange={(v) => { setLevel(v); setJumpTo(null); }} options={LEVELS} />
          </Box>
        )}
      >
        <ToolbarSearch
          look="field"
          value={query}
          onChange={setQuery}
          placeholder="Search"
          ariaLabel="Search the log"
          onKeyDown={(e) => { if (e.key === 'Enter' && matchLines.length) goTo(matchIndex + (e.shiftKey ? -1 : 1)); }}
          end={q ? (
            <>
              <Box component="span" sx={{ ...lab, whiteSpace: 'nowrap' }}>{lineCount ?? ''}</Box>
              <Box component="span" sx={{ ...lab, display: 'flex' }}>
                <ButtonBase aria-label="Previous match" disabled={!matchLines.length} onClick={() => goTo(matchIndex - 1)} sx={arrowSx}>↑</ButtonBase>
                {' '}
                <ButtonBase aria-label="Next match" disabled={!matchLines.length} onClick={() => goTo(matchIndex + 1)} sx={arrowSx}>↓</ButtonBase>
              </Box>
            </>
          ) : null}
        />
        <Box component="span" sx={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: 12 }}>
          <ToggleSwitch flat label="Follow" checked={follow} onChange={(on) => { setFollowChoice(on); if (on) setJumpTo(null); }} />
          Follow
        </Box>
        <ActionButton icon={FileDownloadOutlined} label="Download" disabled={!runId} onClick={download} title={nodeId ? 'Download this step’s log' : 'Download the run’s log'}/>
      </PageHeading>

      {(runs.error || downloadError) && (
        <Alert severity="error" sx={{ m: 1 }} onClose={downloadError ? () => setDownloadError(null) : undefined}>
          {runs.error || downloadError}
        </Alert>
      )}

      <LogStepList run={run} nodeId={nodeId} onPickStep={pickStep} counts={counts} />
      {(entries.loading || runs.loading) && <LinearProgress sx={{ height: 2 }} />}
      {entries.error && <Alert severity="warning" sx={{ m: 1 }}>{entries.error}</Alert>}
      {!runs.loading && !runList.length ? (
        <Typography color="text.secondary" sx={{ p: 3, flexGrow: 1 }}>No runs yet. Logs appear here once a pipeline runs.</Typography>
      ) : (
        <LogLines
          items={entries.items}
          query={q}
          matches={matchSet}
          currentLine={currentLine}
          wrap={wrap}
          hasEarlier={entries.hasEarlier}
          onLoadEarlier={entries.loadEarlier}
          boxRef={boxRef}
          showStep={!nodeId}
          stepName={stepName}
        />
      )}
      <Box sx={{ height: 30, flexShrink: 0, borderTop: 1, borderColor: 'divider', display: 'flex', alignItems: 'center', gap: '14px', px: 2, fontSize: 11, color: 'text.secondary', lineHeight: 'normal' }}>
        {follow && live && (
          <Box component="span" sx={{ color: 'info.main', display: 'flex', alignItems: 'center' }}>
            <Box component="span" sx={{ width: 7, height: 7, borderRadius: '50%', bgcolor: 'info.main', mr: '5px' }} />Streaming
          </Box>
        )}
        {shown.lines > 0 && <span>{plural(shown.lines, 'line')}</span>}
        {shown.lines > 0 && <span>{plural(shown.warnings, 'warning')} · {plural(shown.errors, 'error')}</span>}
        {jumpTo && <Button size="small" sx={{ fontSize: 11 }} onClick={() => setJumpTo(null)}>Back to the latest lines</Button>}
        <Box sx={{ flexGrow: 1 }} />
        <ButtonBase onClick={() => setWrap((w) => !w)} aria-pressed={wrap} sx={{ font: 'inherit', color: wrap ? 'primary.dark' : 'inherit' }}>Wrap lines</ButtonBase>
        <span>Timestamps: local</span>
      </Box>
    </Box>
  );
}
