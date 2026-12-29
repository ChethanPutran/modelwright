// The first rows of a table as a grid whose columns can be sorted by clicking their heading.
import { useCallback, useMemo, useState } from 'react';
import { Alert, Box, LinearProgress, Table, TableBody, TableCell, TableContainer, TableHead, TableRow, TableSortLabel, Typography } from '@mui/material';
import useApiData from '../../../hooks/useApiData';
import { getRows } from '../api';
import { sortRows } from './sortRows';

const NUMERIC = /int|float|double|decimal/i;

export default function TableView({ datasetId, version, variant }) {
  const [sort, setSort] = useState({ index: null, direction: 'asc' });
  const load = useCallback(() => getRows(datasetId, { version, variant }), [datasetId, version, variant]);
  const rows = useApiData(load);
  const data = rows.data;
  const sorted = useMemo(() => sortRows(data?.rows || [], sort.index, sort.direction), [data, sort]);

  const clickColumn = (index) => setSort((s) => (
    s.index !== index ? { index, direction: 'asc' } : s.direction === 'asc' ? { index, direction: 'desc' } : { index: null, direction: 'asc' }
  ));

  if (rows.loading && !data) return <LinearProgress />;
  if (rows.error) return <Alert severity="warning">{String(rows.error)}</Alert>;
  if (!data?.columns?.length) return (
    <Typography variant="body2" sx={{
      color: "text.secondary"
    }}>{data?.message || 'No rows.'}</Typography>
  );
  return (
    <Box>
      <TableContainer sx={{ maxHeight: 460, border: 1, borderColor: 'divider', borderRadius: '8px' }}>
        <Table size="small" stickyHeader aria-label="Rows">
          <TableHead>
            <TableRow>
              {data.columns.map((c, i) => (
                <TableCell key={c.name} align={NUMERIC.test(c.dtype) ? 'right' : 'left'} sortDirection={sort.index === i ? sort.direction : false} sx={{ whiteSpace: 'nowrap' }}>
                  <TableSortLabel active={sort.index === i} direction={sort.index === i ? sort.direction : 'asc'} onClick={() => clickColumn(i)}>
                    {c.name}
                  </TableSortLabel>
                  <Typography component="div" variant="caption" sx={{
                    color: "text.secondary"
                  }}>{c.dtype}</Typography>
                </TableCell>
              ))}
            </TableRow>
          </TableHead>
          <TableBody>
            {sorted.map((row, r) => (
              <TableRow key={r} hover>
                {row.map((v, i) => (
                  <TableCell key={i} align={NUMERIC.test(data.columns[i].dtype) ? 'right' : 'left'} sx={{ maxWidth: 280, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={v === null ? '' : String(v)}>
                    {v === null ? <Box component="span" sx={{ color: 'text.disabled' }}>—</Box> : String(v)}
                  </TableCell>
                ))}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </TableContainer>
      <Typography variant="caption" sx={{
        color: "text.secondary"
      }}>
        The first {data.rows.length.toLocaleString()} {variant ? `${variant} ` : ''}rows; click a heading to sort them (a third click restores the file order).
      </Typography>
    </Box>
  );
}
