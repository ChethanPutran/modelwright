// Facts as label / value rows in a compact borderless table. `rows` = [[label, value], ...]; rows that are falsy or have an
// empty value are left out. `mono` sets the values in the monospace font. look="grid" is the designs' record grid: 11 px
// grey labels, 12 px values on one line (ellipsis, the full value as a tooltip), 7 px 12 px apart; a row's third item
// `{ mono: true }` sets that value in the monospace font.
import { Box, Table, TableBody, TableCell, TableRow } from '@mui/material';
import { MONO_STACK } from '../Theme.jsx';

export default function KeyValueList({ rows, labelWidth = 140, mono = false, sx, look }) {
  const shown = rows.filter(Boolean).filter(([, v]) => v !== null && v !== undefined && v !== '' && v !== false);
  if (look === 'grid') {
    return (
      <Box sx={{ display: 'grid', gridTemplateColumns: `${labelWidth}px minmax(0, 1fr)`, gap: '7px 12px', fontSize: 12, lineHeight: 'normal', ...sx }}>
        {shown.map(([label, value, opts]) => (
          <Box key={label} sx={{ display: 'contents' }}>
            <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>{label}</Box>
            <Box component="span" title={typeof value === 'string' ? value : undefined}
                 sx={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', ...((mono || opts?.mono) && { fontFamily: MONO_STACK, fontSize: 12, lineHeight: 1.55 }) }}>
              {value}
            </Box>
          </Box>
        ))}
      </Box>
    );
  }
  return (
    <Table size="small" sx={sx}>
      <TableBody>
        {shown.map(([label, value]) => (
          <TableRow key={label}>
            <TableCell sx={{ color: 'text.secondary', width: labelWidth, verticalAlign: 'top', border: 0, px: 0, py: '3px' }}>{label}</TableCell>
            <TableCell sx={{ wordBreak: 'break-word', border: 0, px: 0, py: '3px', ...(mono && { fontFamily: MONO_STACK, fontSize: 12 }) }}>{value}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}
