// Save the labelled items as a new version of the source dataset.
import { useState } from 'react';
import { Button, Dialog, DialogActions, DialogContent, DialogTitle, MenuItem, TextField } from '@mui/material';
import Can from '../../components/ui/Can.jsx';

// Values of LabelingSaveVersionRequest.resolve_disagreements (the contract has no options endpoint for them).
const RESOLVE = [
  { value: 'exclude', label: 'Leave out items labelers disagree on' },
  { value: 'majority', label: 'Use the majority label' },
  { value: 'first', label: 'Use the first label given' },
];

export default function SaveVersionDialog({ task, onClose, onSave }) {
  const [note, setNote] = useState(`${task.labelled.toLocaleString()} labelled items`);
  const [resolve, setResolve] = useState(RESOLVE[0].value);
  return (
    <Dialog open onClose={onClose} maxWidth="xs" fullWidth>
      <DialogTitle sx={{ fontSize: 15 }}>Save as a version of {task.dataset_id}</DialogTitle>
      <DialogContent sx={{ display: 'flex', flexDirection: 'column', gap: 2, pt: '8px !important' }}>
        <TextField size="small" label="Note" value={note} onChange={(e) => setNote(e.target.value)} />
        <TextField select size="small" label="Disagreements" value={resolve} onChange={(e) => setResolve(e.target.value)}>
          {RESOLVE.map((r) => <MenuItem key={r.value} value={r.value}>{r.label}</MenuItem>)}
        </TextField>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Cancel</Button>
        <Can action="write" what="save a dataset version"><Button variant="contained" disabled={!note} onClick={() => onSave({ note, resolve_disagreements: resolve })}>Save</Button></Can>
      </DialogActions>
    </Dialog>
  );
}
