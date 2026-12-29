import { useState } from 'react';
import { Dialog, DialogTitle, DialogContent, DialogActions, TextField, Button, Typography } from '@mui/material';
import Can from '../../../components/ui/Can.jsx';

export const SavePipelineDialog = ({ open, onClose, onSave, stageCount }) => {
  const [name, setName] = useState('');
  const [wasOpen, setWasOpen] = useState(false);
  if (open !== wasOpen) {  // a fresh default name each time the dialog opens
    setWasOpen(open);
    if (open) setName(`Pipeline ${new Date().toLocaleString()}`);
  }

  const submit = () => {
    onSave(name.trim() || `Pipeline ${new Date().toLocaleString()}`);
    onClose();
  };

  return (
    <Dialog open={open} onClose={onClose}>
      <DialogTitle>Save Pipeline</DialogTitle>
      <DialogContent>
        <TextField
          autoFocus margin="dense" label="Pipeline Name" fullWidth variant="outlined"
          value={name} onChange={(e) => setName(e.target.value)}
          placeholder="Enter a name for this pipeline"
        />
        <Typography
          variant="caption"
          sx={{
            color: "text.secondary",
            mt: 1,
            display: 'block'
          }}>
          {stageCount} stage{stageCount !== 1 ? 's' : ''} will be saved
        </Typography>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Cancel</Button>
        <Can action="write" what="save a pipeline"><Button onClick={submit} variant="contained">Save</Button></Can>
      </DialogActions>
    </Dialog>
  );
};