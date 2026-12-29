// Items where labelers gave different labels.
import { Button, Dialog, DialogActions, DialogContent, DialogTitle, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow } from '@mui/material';
import RowName from '../../components/ui/RowName';
import useApiData from '../../hooks/useApiData';
import { getDisagreements } from './api';

export default function DisagreementsDialog({ taskId, onClose, onOpen }) {
  const page = useApiData(() => getDisagreements(taskId), `dis|${taskId}`);
  return (
    <Dialog open onClose={onClose} maxWidth="sm" fullWidth>
      <DialogTitle sx={{ fontSize: 15 }}>Disagreements to review</DialogTitle>
      <DialogContent>
        {page.loading && <LinearProgress />}
        <Table size="small">
          <TableHead><TableRow><TableCell>Item</TableCell><TableCell>Labels</TableCell></TableRow></TableHead>
          <TableBody>
            {(page.data?.items || []).map((d) => (
              <TableRow key={d.item_id} hover sx={{ cursor: 'pointer' }} onClick={() => onOpen(d.item_id)}>
                <TableCell><RowName onClick={() => onOpen(d.item_id)}>{d.file_name}</RowName></TableCell>
                <TableCell>{d.labels.map((l) => `${l.user_name}: ${l.label}`).join(' · ')}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </DialogContent>
      <DialogActions><Button onClick={onClose}>Close</Button></DialogActions>
    </Dialog>
  );
}
