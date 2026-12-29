// The end of one worker's log (D28 phase 3): asked of the machine's node agent when opened and on Refresh, redacted by
// the agent and the API, at most 64 KB. Platform admins only; each read is in the audit log.
import { useEffect, useRef } from 'react';
import { Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, LinearProgress, Typography } from '@mui/material';
import CodeBlock from '../../../components/ui/CodeBlock.jsx';
import { useApiData } from '../../../hooks/useApiData';
import { formatBytes, formatTime } from '../../../utils/format';
import { getWorkerLog } from '../api';
import { logNote } from '../machineModel';

function LogBody({ machineId, unit, onClose }) {
  const { data, error, loading, reload } = useApiData(() => getWorkerLog(machineId, unit), `worker-log:${machineId}/${unit}`);
  const block = useRef(null);
  useEffect(() => { // the newest lines are the ones looked for: open at the end
    const pre = block.current?.querySelector('pre');
    if (pre) pre.scrollTop = pre.scrollHeight;
  }, [data]);
  return (
    <>
      <DialogContent sx={{ pt: 0 }}>
        {loading && <LinearProgress sx={{ mb: 1 }} />}
        {error && <Alert severity="warning">Could not read the log: {error}</Alert>}
        {data && !data.available && <Alert severity="info">{data.detail || 'This machine keeps no log of that worker.'}</Alert>}
        {data?.available && (
          <>
            <Typography sx={{ fontSize: 12, color: 'text.secondary', mb: 1 }}>{logNote(data, formatBytes, formatTime)}</Typography>
            <Box ref={block}><CodeBlock code={data.text || '(empty)'} language="text" maxHeight="60vh" /></Box>
          </>
        )}
      </DialogContent>
      <DialogActions>
        <Button onClick={reload} disabled={loading}>Refresh</Button>
        <Button onClick={onClose}>Close</Button>
      </DialogActions>
    </>
  );
}

export default function WorkerLogDialog({ machineId, unit, onClose }) {
  return (
    <Dialog open={Boolean(unit)} onClose={onClose} maxWidth="lg" fullWidth>
      <DialogTitle>{`Log of ${unit}`}</DialogTitle>
      {unit && <LogBody machineId={machineId} unit={unit} onClose={onClose} />}
    </Dialog>
  );
}
