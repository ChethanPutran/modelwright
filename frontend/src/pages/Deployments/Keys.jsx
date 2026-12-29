// A deployment's per-user API keys (D26 §5.2): your keys (an owner sees everyone's), create one (shown once), revoke.
import { useCallback, useState } from 'react';
import {
  Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, TextField, Typography,
} from '@mui/material';
import Can from '../../components/ui/Can.jsx';
import { MONO_STACK } from '../../components/Theme';
import { useApiData } from '../../hooks/useApiData';
import { errorText } from '../../utils/plannedAction';
import { createKey, listKeys, revokeKey } from './api';
import { keyLine } from './keys';

function KeysBody({ deploymentId }) {
  const loader = useCallback(() => listKeys(deploymentId), [deploymentId]);
  const { data, error, reload } = useApiData(loader);
  const [name, setName] = useState('');
  const [days, setDays] = useState('90');
  const [rate, setRate] = useState('');
  const [created, setCreated] = useState(null);
  const [problem, setProblem] = useState(null);

  const create = async () => {
    setProblem(null);
    try {
      const body = { name: name.trim() };
      if (days) body.expires_in_days = Number(days);
      if (rate) body.rate_limit_per_minute = Number(rate);
      setCreated(await createKey(deploymentId, body));
      setName('');
      reload();
    } catch (err) {
      setProblem(errorText(err));
    }
  };
  const revoke = async (key) => {
    setProblem(null);
    try {
      await revokeKey(deploymentId, key.id);
      reload();
    } catch (err) {
      setProblem(errorText(err));
    }
  };

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5 }}>
      {(error || problem) && <Alert severity="error">{problem || error}</Alert>}
      {created && (
        <Alert severity="success" onClose={() => setCreated(null)}>
          <Typography variant="body2">Copy the key now: it is not shown again.</Typography>
          <Box component="code" sx={{ fontFamily: MONO_STACK, fontSize: 12, wordBreak: 'break-all' }}>{created.key}</Box>
          <Box>
            <Button size="small" onClick={() => navigator.clipboard?.writeText(created.key)}>Copy</Button>
          </Box>
          {created.applied_to.length === 0 && (
            <Typography variant="caption" sx={{
              display: "block"
            }}>No running container has it yet; it starts working when they next get it (after a restart or Start).</Typography>
          )}
        </Alert>
      )}
      <Can action="deploy" what="create an API key">
        <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap', alignItems: 'center' }}>
          <TextField size="small" label="Name" value={name} onChange={(e) => setName(e.target.value)} />
          <TextField size="small" label="Expires in (days)" type="number" value={days} onChange={(e) => setDays(e.target.value)} sx={{ width: 150 }} />
          <TextField size="small" label="Limit (per minute)" type="number" value={rate} onChange={(e) => setRate(e.target.value)} sx={{ width: 160 }}
                     helperText="empty = the deployment's" />
          <Button variant="contained" disabled={!name.trim()} onClick={create}>Create key</Button>
        </Box>
      </Can>
      {data && data.length === 0 && <Typography variant="body2" sx={{
        color: "text.secondary"
      }}>No keys yet.</Typography>}
      {(data || []).map((key) => (
        <Box key={key.id} sx={{ display: 'flex', alignItems: 'center', gap: 1, p: '8px 10px', border: 1, borderColor: 'divider', borderRadius: '8px' }}>
          <Box sx={{ flexGrow: 1, minWidth: 0 }}>
            <Typography variant="body2" sx={{ fontWeight: 600 }}>{key.name}</Typography>
            <Typography variant="caption" sx={{
              color: "text.secondary"
            }}>{keyLine(key)}</Typography>
          </Box>
          {key.state === 'active' && <Button size="small" color="error" onClick={() => revoke(key)}>Revoke</Button>}
        </Box>
      ))}
    </Box>
  );
}

export default function Keys({ deploymentId, open, onClose }) {
  return (
    <Dialog open={open} onClose={onClose} fullWidth maxWidth="sm">
      <DialogTitle>API keys</DialogTitle>
      <DialogContent>{open && <KeysBody deploymentId={deploymentId} />}</DialogContent>
      <DialogActions><Button onClick={onClose}>Close</Button></DialogActions>
    </Dialog>
  );
}
