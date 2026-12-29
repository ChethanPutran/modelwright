// Samples as a compact list: file, label and note on one row (the grid's alternative for images).
import { Table, TableBody, TableCell, TableRow, Typography } from '@mui/material';

export default function SampleList({ items }) {
  return (
    <Table size="small" aria-label="Samples">
      <TableBody>
        {items.map((s) => (
          <TableRow key={s.sample_id} hover>
            <TableCell sx={{ fontFamily: 'ui-monospace, Menlo, monospace', fontSize: 12, wordBreak: 'break-all' }}>{s.path}</TableCell>
            <TableCell sx={{ whiteSpace: 'nowrap' }}>{s.label || ''}</TableCell>
            <TableCell>{s.note && <Typography variant="caption" sx={{
              color: "warning.main"
            }}>{s.note}</Typography>}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}
