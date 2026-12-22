// Live logs of one deployment (D26 §4): the deploy step's startup log while it builds and starts, then the model
// servers' output as it is written (Docker containers or Kubernetes pods), streamed from the backend as server-sent
// events. Filter by source, search, follow the end, wrap, download.
import { useEffect, useMemo, useReducer, useRef, useState } from 'react';
import {
  Alert, Box, Button, Chip, Dialog, DialogContent, DialogTitle, FormControlLabel, MenuItem, Switch, TextField,
} from '@mui/material';
import { apiService } from '../../services/api';
import { errorText } from '../../utils/plannedAction';
import LogLines from '../Runs/LogViewer/LogLines';
import {
  PHASE_LABEL, STARTUP, asText, initialState, logsPath, reduce, sourcesOf, visibleLines,
} from './liveLogs';

const PHASE_COLOR = { startup: 'warning', live: 'success', ended: 'default', connecting: 'default' };

function streamReducer(state, action) {
  if (action.type === 'reset') return initialState();
  if (action.type === 'ended') return { ...state, phase: 'ended' };
  if (action.type === 'error') return { ...state, phase: 'ended', notice: action.text };
  return reduce(state, action.event, action.data);
}

function download(deploymentId, lines) {
  const url = URL.createObjectURL(new Blob([asText(lines)], { type: 'text/plain' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = `deployment-${deploymentId}.log`;
  a.click();
  URL.revokeObjectURL(url);
}

function LiveLogsBody({ deploymentId }) {
  const [state, dispatch] = useReducer(streamReducer, undefined, initialState);
  const [attempt, setAttempt] = useState(0);
  const [source, setSource] = useState('');
  const [query, setQuery] = useState('');
  const [follow, setFollow] = useState(true);
  const [wrap, setWrap] = useState(true);
  const boxRef = useRef(null);

  useEffect(() => {
    const controller = new AbortController();
    apiService
      .stream(logsPath(deploymentId), null, (event, data) => dispatch({ type: 'event', event, data }),
        { method: 'GET', signal: controller.signal })
      .then(() => dispatch({ type: 'ended' }))
      .catch((err) => {
        if (!controller.signal.aborted) dispatch({ type: 'error', text: errorText(err) });
      });
    return () => controller.abort();
  }, [deploymentId, attempt]);

  const shown = useMemo(() => visibleLines(state.lines, source, query), [state.lines, source, query]);
  const matches = useMemo(() => new Set(query ? shown.map((l) => l.line) : []), [shown, query]);
  const sources = sourcesOf(state.lines);

  useEffect(() => {
    if (follow && boxRef.current) boxRef.current.scrollTop = boxRef.current.scrollHeight;
  }, [shown, follow]);

  const reconnect = () => {
    dispatch({ type: 'reset' });
    setAttempt((n) => n + 1);
  };

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1, height: '70vh', minHeight: 0 }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap' }}>
        <Chip size="small" label={PHASE_LABEL[state.phase] || state.phase} color={PHASE_COLOR[state.phase] || 'default'} />
        <TextField select size="small" label="Source" value={source} onChange={(e) => setSource(e.target.value)} sx={{ minWidth: 160 }}>
          <MenuItem value="">All</MenuItem>
          {sources.map((s) => <MenuItem key={s} value={s}>{s === STARTUP ? 'Startup (deploy step)' : s}</MenuItem>)}
        </TextField>
        <TextField size="small" label="Search" value={query} onChange={(e) => setQuery(e.target.value)} sx={{ minWidth: 200 }} />
        <FormControlLabel control={<Switch size="small" checked={follow} onChange={(e) => setFollow(e.target.checked)} />} label="Follow" />
        <FormControlLabel control={<Switch size="small" checked={wrap} onChange={(e) => setWrap(e.target.checked)} />} label="Wrap" />
        <Box sx={{ flexGrow: 1 }} />
        {state.phase === 'ended' && <Button variant="outlined" onClick={reconnect}>Reconnect</Button>}
        <Button variant="outlined" disabled={!shown.length} onClick={() => download(deploymentId, shown)}>Download</Button>
      </Box>
      {state.notice && <Alert severity="info">{state.notice}</Alert>}
      <Box sx={{ display: 'flex', flexDirection: 'column', flexGrow: 1, minHeight: 0, border: 1, borderColor: 'divider', borderRadius: '8px', overflow: 'hidden' }}>
        <LogLines
          items={shown} query={query} matches={matches} currentLine={null} wrap={wrap} boxRef={boxRef}
          showStep stepName={(s) => s}
        />
      </Box>
    </Box>
  );
}

export default function LiveLogs({ deploymentId, open, onClose }) {
  return (
    <Dialog open={open} onClose={onClose} fullWidth maxWidth="lg">
      <DialogTitle>Live logs</DialogTitle>
      <DialogContent>{open && <LiveLogsBody deploymentId={deploymentId} />}</DialogContent>
    </Dialog>
  );
}
