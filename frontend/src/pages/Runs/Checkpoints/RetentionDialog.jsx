// The project's checkpoint retention policy: keep the best N by a metric, plus the last.
import { useState } from 'react';
import { Button, Checkbox, Dialog, DialogActions, DialogContent, DialogTitle, FormControlLabel, TextField, Typography } from '@mui/material';
import useApiData from '../../../hooks/useApiData';
import { formatBytes } from '../../../utils/format';
import { getRetention } from '../api';
import Can from '../../../components/ui/Can.jsx';

export default function RetentionDialog({ metrics, onClose, onSave }) {
  const current = useApiData(getRetention);
  const [edit, setEdit] = useState(null);
  const [applyToExisting, setApplyToExisting] = useState(false);
  const policy = edit ?? current.data;
  const set = (patch) => setEdit({ ...policy, ...patch });
  return (
    <Dialog open onClose={onClose} maxWidth="xs" fullWidth>
      <DialogTitle sx={{ fontSize: 15 }}>Checkpoint retention</DialogTitle>
      {policy && (
        <DialogContent sx={{ display: 'flex', flexDirection: 'column', gap: 2, pt: '8px !important' }}>
          <TextField size="small" type="number" label="Keep the best" value={policy.keep_best}
                     onChange={(e) => set({ keep_best: Math.max(0, Number(e.target.value)) })} />
          <TextField select size="small" label="By metric" value={policy.metric} onChange={(e) => set({ metric: e.target.value })}
                     slotProps={{ select: { native: true } }}>
            {[...new Set([policy.metric, ...metrics])].map((m) => <option key={m} value={m}>{m}</option>)}
          </TextField>
          <TextField select size="small" label="Best is" value={policy.mode} onChange={(e) => set({ mode: e.target.value })}
                     slotProps={{ select: { native: true } }}>
            <option value="max">the highest value</option>
            <option value="min">the lowest value</option>
          </TextField>
          <FormControlLabel control={<Checkbox checked={policy.keep_last} onChange={(e) => set({ keep_last: e.target.checked })} />} label="Also keep the last checkpoint" />
          <FormControlLabel
            control={<Checkbox checked={applyToExisting} onChange={(e) => setApplyToExisting(e.target.checked)} />}
            label="Also prune the checkpoints of this project's finished runs (deletes files)"
          />
          {policy.quota_bytes != null && <Typography variant="caption" color="text.secondary">Project quota: {formatBytes(policy.quota_bytes)}</Typography>}
        </DialogContent>
      )}
      <DialogActions>
        <Button onClick={onClose}>Cancel</Button>
        <Can action="deploy" what="change the retention policy"><Button variant="contained" disabled={!policy} onClick={() => onSave(policy, applyToExisting)}>Save</Button></Can>
      </DialogActions>
    </Dialog>
  );
}
