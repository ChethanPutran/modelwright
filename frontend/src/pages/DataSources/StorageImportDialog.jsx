// Import the files and folders picked on a storage connection, as a new dataset or a new version of one.
import { useState } from 'react';
import { Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, MenuItem, TextField, Typography } from '@mui/material';
import ActionNotice from '../../components/ui/ActionNotice';
import Can from '../../components/ui/Can.jsx';
import useApiData from '../../hooks/useApiData';
import usePlannedAction from '../../hooks/usePlannedAction';
import { importFromConnection, listDatasets } from './api';

const MAX_LISTED = 8;
const lastPart = (uri) => uri.replace(/\/+$/, '').split('/').pop();

export default function StorageImportDialog({ connection, picks, onClose }) {
  const datasets = useApiData(listDatasets);
  const [form, setForm] = useState({ target: '', name: lastPart(connection.uri) });
  const [started, setStarted] = useState(false);
  const action = usePlannedAction();

  const submit = async () => {
    const res = await action.run(
      () => importFromConnection(connection.id, {
        paths: picks.map((p) => p.path), dataset_id: form.target || null, name: form.target ? null : form.name,
      }),
      (r) => `Import started (job ${r.job_id}). The dataset appears under Datasets when it finishes.`,
    );
    if (res) setStarted(true);
  };

  return (
    <Dialog open onClose={onClose} maxWidth="sm" fullWidth>
      <DialogTitle sx={{ fontSize: 15 }}>Import from {connection.display_uri ?? connection.uri}</DialogTitle>
      <DialogContent sx={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
        <Box>
          <Typography variant="caption" sx={{
            color: "text.secondary"
          }}>
            {`${picks.length} picked. Folders are copied whole and keep their layout; the dataset size limit applies to everything picked.`}
          </Typography>
          <Box component="ul" sx={{ m: '4px 0 0', pl: '18px', fontSize: 12 }}>
            {picks.slice(0, MAX_LISTED).map((p) => <li key={p.path}>{`${p.path}${p.kind === 'folder' ? '/' : ''}`}</li>)}
            {picks.length > MAX_LISTED && <li>{`and ${picks.length - MAX_LISTED} more`}</li>}
          </Box>
        </Box>
        <TextField select size="small" label="Import as" value={form.target} disabled={started} onChange={(e) => setForm({ ...form, target: e.target.value })}>
          <MenuItem value="">A new dataset</MenuItem>
          {(datasets.data || []).map((ds) => <MenuItem key={ds.id} value={ds.id}>A new version of {ds.name}</MenuItem>)}
        </TextField>
        {!form.target && <TextField size="small" label="Dataset name" value={form.name} disabled={started} onChange={(e) => setForm({ ...form, name: e.target.value })} />}
        <ActionNotice notice={action.notice} onClose={action.clear} />
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Close</Button>
        <Can action="write" what="import a dataset">
          <Button variant="contained" disabled={started || action.busy || (!form.target && !form.name.trim())} onClick={submit}>Import</Button>
        </Can>
      </DialogActions>
    </Dialog>
  );
}
