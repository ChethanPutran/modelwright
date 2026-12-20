// Register a checkpoint as a new version of a model in the registry, with this run as its lineage.
import { useState } from 'react';
import { Button, Dialog, DialogActions, DialogContent, DialogTitle, TextField } from '@mui/material';
import Can from '../../../components/ui/Can.jsx';

export default function PromoteDialog({ checkpoint, defaultNote, onClose, onPromote }) {
  const [modelName, setModelName] = useState('');
  const [note, setNote] = useState(defaultNote);
  return (
    <Dialog open onClose={onClose} maxWidth="xs" fullWidth>
      <DialogTitle sx={{ fontSize: 15 }}>Promote epoch {checkpoint.epoch ?? checkpoint.step} to a model</DialogTitle>
      <DialogContent sx={{ display: 'flex', flexDirection: 'column', gap: 2, pt: '8px !important' }}>
        <TextField size="small" label="Model name" value={modelName} onChange={(e) => setModelName(e.target.value)}
                   helperText="A new version is added to this registry model" autoFocus />
        <TextField size="small" label="Note" value={note} onChange={(e) => setNote(e.target.value)} />
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Cancel</Button>
        <Can action="write" what="promote a checkpoint"><Button variant="contained" disabled={!modelName.trim()} onClick={() => onPromote({ model_name: modelName.trim(), note: note || null })}>Promote</Button></Can>
      </DialogActions>
    </Dialog>
  );
}
