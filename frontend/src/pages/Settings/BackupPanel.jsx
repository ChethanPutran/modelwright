// Admins' backup and restore of the saved preferences file (var/config/settings.json, the /settings/ routes):
// back it up, restore or delete a backup, download it as JSON, load a JSON file, or reset it to the shipped defaults.
// Every change asks first. Backups and Reset cover the saved runtime values above too (ISS-0273); backend/.env is not part of them.
import { useRef, useState } from 'react';
import { Alert, Box, Button, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Panel, smallButtonSx, useConfirm } from '../../components/ui';
import useApiData from '../../hooks/useApiData';
import { settingsAPI } from '../../services/settingsAPI';
import { formatTime } from '../../utils/format';
import { saveBlob } from '../../utils/download';
import { errorText, runAction } from '../../utils/plannedAction';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined, FileDownloadOutlined } from '@mui/icons-material';
import { LIST_PANEL_BODY_SX } from '../../components/ui/tableStyles';

const listBackups = () => settingsAPI.getBackups();
const sizeText = (bytes) => (bytes >= 1024 ? `${(bytes / 1024).toFixed(1)} KB` : `${bytes} B`);

export default function BackupPanel() {
  const backups = useApiData(listBackups);
  const [notice, setNotice] = useState(null);
  const [confirm, confirmDialog] = useConfirm();
  const fileRef = useRef(null);
  const act = async (action, doneText) => {
    setNotice(await runAction(action, doneText));
    backups.reload();
  };

  const backUp = () => act(() => settingsAPI.createBackup(), (r) => `Backed up as ${r.backup_id}.`);
  const exportFile = async () => {
    try {
      const data = await settingsAPI.exportSettings();
      saveBlob(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }), 'settings.json');
    } catch (err) {
      setNotice({ severity: 'error', text: errorText(err) });
    }
  };
  const importFile = async (file) => {
    if (!file) return;
    let parsed;
    try {
      parsed = JSON.parse(await file.text());
    } catch {
      setNotice({ severity: 'error', text: `${file.name} is not a JSON file.` });
      return;
    }
    const ok = await confirm({
      title: `Load ${file.name}?`,
      message: 'It replaces the saved preferences. Back them up first if you may want them back.',
      confirmLabel: 'Load', destructive: true,
    });
    if (ok) act(() => settingsAPI.importSettings(parsed?.settings ?? parsed), `Loaded ${file.name}.`);
  };
  const reset = async () => {
    const ok = await confirm({
      title: 'Reset the saved preferences?', message: 'They go back to the shipped defaults. Backups are kept.',
      confirmLabel: 'Reset', destructive: true,
    });
    if (ok) act(() => settingsAPI.resetSettings(), 'Preferences reset to the defaults.');
  };
  const restore = async (b) => {
    const ok = await confirm({
      title: `Restore ${b.backup_id}?`, message: `The saved preferences are replaced by the backup of ${formatTime(b.created_at)}.`,
      confirmLabel: 'Restore', destructive: true,
    });
    if (ok) act(() => settingsAPI.restoreBackup(b.backup_id), `Restored ${b.backup_id}.`);
  };
  const remove = async (b) => {
    const ok = await confirm({ title: `Delete ${b.backup_id}?`, message: 'The backup file is deleted.', confirmLabel: 'Delete', destructive: true });
    if (ok) act(() => settingsAPI.deleteBackup(b.backup_id), `Deleted ${b.backup_id}.`);
  };

  const items = backups.data?.backups || [];
  return (
    <Panel
      title="Backup and restore"
      sx={{ maxWidth: 900, mx: 'auto', mt: 2, borderRadius: '12px', borderColor: 'line.frame' }}
      bodySx={LIST_PANEL_BODY_SX}
      actions={(
        <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.75 }}>
          <ActionButton icon={FileDownloadOutlined} label="Export…" onClick={exportFile}/>
          <Button size="small" variant="outlined" sx={smallButtonSx} onClick={() => fileRef.current?.click()}>Import…</Button>
          <Button size="small" variant="outlined" sx={{ ...smallButtonSx, color: 'error.main' }} onClick={reset}>Reset…</Button>
          <Button size="small" variant="contained" sx={smallButtonSx} onClick={backUp}>Back Up Now</Button>
          <input ref={fileRef} type="file" accept="application/json,.json" hidden aria-label="Settings file"
            onChange={(e) => { importFile(e.target.files?.[0]); e.target.value = ''; }} />
        </Box>
      )}
    >
      <Typography sx={{ px: 2, pb: 1, fontSize: 12, color: 'text.secondary' }}>
        The saved preferences file (config/settings.json) and the values saved above. backend/.env is not included. Admins only.
      </Typography>
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)} sx={{ mx: 2, mb: 1 }}>{notice.text}</Alert>}
      {backups.error && <Alert severity="error" sx={{ mx: 2, mb: 1 }}>{backups.error}</Alert>}
      {backups.data && items.length === 0 ? (
        <Typography
          variant="body2"
          sx={{
            color: "text.secondary",
            px: 2,
            pb: 1.5
          }}>No backups yet.</Typography>
      ) : (
        <Table size="small" aria-label="Settings backups">
          <TableHead>
            <TableRow>
              <TableCell>Backup</TableCell>
              <TableCell>Created</TableCell>
              <TableCell align="right">Size</TableCell>
              <TableCell />
            </TableRow>
          </TableHead>
          <TableBody>
            {items.map((b) => (
              <TableRow key={b.backup_id}>
                <TableCell sx={{ fontWeight: 600 }}>{b.backup_id}</TableCell>
                <TableCell>{formatTime(b.created_at)}</TableCell>
                <TableCell align="right">{sizeText(b.size_bytes || 0)}</TableCell>
                <TableCell align="right" sx={{ whiteSpace: 'nowrap' }}>
                  <Box sx={{ display: 'inline-flex', gap: 0.75 }}>
                    <Button size="small" variant="outlined" sx={smallButtonSx} aria-label={`Restore ${b.backup_id}`} onClick={() => restore(b)}>Restore…</Button>
                    <ActionButton icon={DeleteOutlineOutlined} label="Delete…" color="error" aria-label={`Delete ${b.backup_id}`}
                      onClick={() => remove(b)}/>
                  </Box>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      {confirmDialog}
    </Panel>
  );
}
