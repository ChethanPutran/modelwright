// "Import": upload a bundle, see which items are new, identical, another version or a name clash, choose keep /
// replace / rename for each, and apply.
import { useRef, useState } from 'react';
import { Alert, Box, Button, MenuItem, Table, TableBody, TableCell, TableHead, TableRow, TextField, Typography } from '@mui/material';
import { CloudUpload } from '@mui/icons-material';
import { StatusDot, statusLabel } from '../../components/ui';
import { formatTime } from '../../utils/format';
import { runAction } from '../../utils/plannedAction';
import { applyImport, uploadImport } from './api';
import Can from '../../components/ui/Can.jsx';

// Presentation only: tone of an item's import status.
const TONE = { new: 'completed', identical: 'skipped', exists_other_version: 'paused', name_clash: 'failed' };
const RESOLUTIONS = ['keep', 'replace', 'rename'];

export default function ImportPanel({ onCancel }) {
  const input = useRef(null);
  const [preview, setPreview] = useState(null);
  const [choices, setChoices] = useState({});
  const [renames, setRenames] = useState({});
  const [message, setMessage] = useState(null);

  const upload = async (file) => {
    if (!file) return;
    const result = await runAction(() => uploadImport(file), 'Checked the bundle.');
    if (result.data) {
      setPreview(result.data);
      setChoices(Object.fromEntries(result.data.items.map((i) => [i.key, i.default_resolution])));
      setMessage(null);
    } else {
      setMessage(result);
    }
  };

  const apply = async () => {
    const renameTo = Object.fromEntries(Object.entries(renames).filter(([k, v]) => choices[k] === 'rename' && v));
    setMessage(await runAction(() => applyImport(preview.import_id, { resolutions: choices, rename_to: renameTo }), 'Importing; follow it in Active Jobs.'));
  };

  return (
    <>
      <Box sx={{ px: 2.5, py: 1.5, display: 'flex', flexDirection: 'column', gap: 1.25 }}>
        <input ref={input} type="file" accept=".mwbundle" hidden onChange={(e) => { upload(e.target.files?.[0]); e.target.value = ''; }} />
        {!preview && (
          <Box sx={{ border: 1, borderStyle: 'dashed', borderColor: 'divider', borderRadius: 2, p: 3, textAlign: 'center' }}>
            <Can action="write" what="import a bundle"><Button variant="outlined" startIcon={<CloudUpload />} onClick={() => input.current?.click()}>Choose a .mwbundle file</Button></Can>
          </Box>
        )}
        {preview && (
          <>
            <Typography variant="body2">
              From <b>{preview.source_project_name}</b> · signature {preview.signature_valid ? 'valid' : 'NOT valid'} · hashes {preview.hashes_valid ? 'valid' : 'NOT valid'}
            </Typography>
            {(!preview.signature_valid || !preview.hashes_valid) && <Alert severity="error">The bundle cannot be imported: it was changed after it was signed, or signed by another installation.</Alert>}
            <Table size="small" aria-label="Items to import">
              <TableHead>
                <TableRow><TableCell>Item</TableCell><TableCell>Status</TableCell><TableCell>Choice</TableCell></TableRow>
              </TableHead>
              <TableBody>
                {preview.items.map((i) => (
                  <TableRow key={i.key}>
                    <TableCell>{i.label}{i.existing_label && <Typography variant="caption" component="div" sx={{
                      color: "text.secondary"
                    }}>here: {i.existing_label}</Typography>}</TableCell>
                    <TableCell><StatusDot status={TONE[i.status] || i.status} label={statusLabel(i.status)} /></TableCell>
                    <TableCell>
                      <TextField select size="small" variant="standard" value={choices[i.key]}
                        onChange={(e) => setChoices({ ...choices, [i.key]: e.target.value })}>
                        {RESOLUTIONS.map((r) => <MenuItem key={r} value={r}>{r}</MenuItem>)}
                      </TextField>
                      {choices[i.key] === 'rename' && (
                        <TextField size="small" variant="standard" placeholder="new name" sx={{ ml: 1, width: 160 }} value={renames[i.key] || ''}
                          onChange={(e) => setRenames({ ...renames, [i.key]: e.target.value })} />
                      )}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
            <Typography variant="caption" sx={{
              color: "text.secondary"
            }}>The uploaded file is kept until {formatTime(preview.expires_at)}.</Typography>
          </>
        )}
        <Typography variant="caption" sx={{
          color: "text.secondary"
        }}>
          Import shows a preview first: which items are new, which already exist at another version, and which names
          clash. You choose keep, replace or rename for each.
        </Typography>
        {message && <Alert severity={message.severity} onClose={() => setMessage(null)}>{message.text}</Alert>}
      </Box>
      <Box sx={{ display: 'flex', gap: 1, justifyContent: 'flex-end', px: 2.5, py: 1.5, borderTop: 1, borderColor: 'divider', bgcolor: 'action.hover' }}>
        <Button variant="outlined" onClick={onCancel}>Cancel</Button>
        <Can action="write" what="import a bundle"><Button variant="contained" disabled={!preview || !preview.signature_valid || !preview.hashes_valid} onClick={apply}>Import</Button></Can>
      </Box>
    </>
  );
}
