// Rows compared across columns (runs, versions): a label column, one column per item, an optional marked best cell
// per row. columns: [{ key, label }]; rows: [{ key, label, values: { [columnKey]: node }, best?: columnKey }].
// `sx` styles the table (e.g. cardTableSx); `labelColor` colours the row labels (grey by default). look="grid" is the
// Compare design's borderless grid: a grey head row, 12 px cells 8 px apart, the best value bold with ▲.
import { Box, Table, TableBody, TableCell, TableHead, TableRow } from '@mui/material';

// A long value wraps, and past three lines is cut with an ellipsis (the full text is the cell's tooltip), so it never
// widens its column or pushes the others out of line.
const CLAMP = { minWidth: 0, overflow: 'hidden', overflowWrap: 'anywhere', display: '-webkit-box', WebkitBoxOrient: 'vertical', WebkitLineClamp: 3 };

function Grid({ columns, rows, labelHeader, ariaLabel, labelColor }) {
  const head = { color: 'text.secondary', ...CLAMP };
  return (
    <Box role="table" aria-label={ariaLabel} sx={{ display: 'grid', gridTemplateColumns: `minmax(0, 1.4fr) repeat(${columns.length}, minmax(0, 1fr))`, rowGap: '8px', fontSize: 12, lineHeight: 'normal' }}>
      <Box role="row" sx={{ display: 'contents' }}>
        <Box component="span" role="columnheader" sx={head}>{labelHeader}</Box>
        {columns.map((c) => <Box component="span" role="columnheader" key={c.key} title={String(c.label)} sx={head}>{c.label}</Box>)}
      </Box>
      {rows.map((r) => (
        <Box role="row" key={r.key} sx={{ display: 'contents' }}>
          <Box component="span" role="rowheader" title={String(r.label)} sx={{ color: labelColor, ...CLAMP }}>{r.label}</Box>
          {columns.map((c) => {
            const text = `${r.values[c.key] ?? '—'}${r.best === c.key ? ' ▲' : ''}`;
            return <Box component="span" role="cell" key={c.key} title={text} sx={{ fontWeight: r.best === c.key ? 700 : 400, ...CLAMP }}>{text}</Box>;
          })}
        </Box>
      ))}
    </Box>
  );
}

export default function ComparisonTable({ columns, rows, labelHeader = '', ariaLabel, sx, labelColor = 'text.secondary', look }) {
  if (look === 'grid') return <Grid columns={columns} rows={rows} labelHeader={labelHeader} ariaLabel={ariaLabel} labelColor={labelColor} />;
  return (
    <Table size="small" aria-label={ariaLabel} sx={sx}>
      <TableHead>
        <TableRow>
          <TableCell>{labelHeader}</TableCell>
          {columns.map((c) => <TableCell key={c.key} align="right">{c.label}</TableCell>)}
        </TableRow>
      </TableHead>
      <TableBody>
        {rows.map((r) => (
          <TableRow key={r.key}>
            <TableCell sx={{ color: labelColor }}>{r.label}</TableCell>
            {columns.map((c) => (
              <TableCell key={c.key} align="right" sx={{ fontWeight: r.best === c.key ? 700 : 400, fontVariantNumeric: 'tabular-nums' }}>
                {r.values[c.key] ?? '—'}{r.best === c.key ? ' ▲' : ''}
              </TableCell>
            ))}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}
