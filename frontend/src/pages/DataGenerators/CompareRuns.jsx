// Utility of two runs side by side (D25 §8.12): did the change between them make the generated rows more useful?
import { useState } from 'react';
import { Alert, Box, Button, MenuItem, Table, TableBody, TableCell, TableHead, TableRow, TextField, Typography } from '@mui/material';
import { errorText } from '../../utils/plannedAction';
import { getReport } from './api';
import { changeText, compareUtility } from './generatorDocument';

const label = (r) => `${r.run_number ? `Run ${r.run_number}` : r.execution_id.slice(0, 8)}${r.revision ? ` (r${r.revision})` : ''}`;
const score = (value) => (value === null ? 'n/a' : value.toFixed(3));

export default function CompareRuns({ generatorId, runs }) {
  const finished = runs.filter((r) => r.dataset_id);
  const [pair, setPair] = useState({ first: '', second: '' });
  const [state, setState] = useState({ busy: false, error: null, result: null });
  if (finished.length < 2) return null;

  const compare = async () => {
    setState({ busy: true, error: null, result: null });
    try {
      const [a, b] = await Promise.all([getReport(generatorId, pair.first), getReport(generatorId, pair.second)]);
      setState({ busy: false, error: null, result: compareUtility(a.utility, b.utility) });
    } catch (e) {
      setState({ busy: false, error: errorText(e), result: null });
    }
  };
  const { result } = state;
  const names = Object.fromEntries(finished.map((r) => [r.execution_id, label(r)]));
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1, mt: 1 }} aria-label="Compare runs">
      <Typography sx={{ fontSize: 13, fontWeight: 600 }}>Compare the utility of two runs</Typography>
      <Box sx={{ display: 'flex', gap: 1, alignItems: 'flex-start', flexWrap: 'wrap' }}>
        {['first', 'second'].map((key) => (
          <TextField key={key} select size="small" label={key === 'first' ? 'Run' : 'Against'} value={pair[key]} sx={{ minWidth: 180 }}
            onChange={(e) => setPair({ ...pair, [key]: e.target.value })}>
            {finished.map((r) => <MenuItem key={r.execution_id} value={r.execution_id} disabled={pair[key === 'first' ? 'second' : 'first'] === r.execution_id}>{label(r)}</MenuItem>)}
          </TextField>
        ))}
        <Button variant="outlined" onClick={compare} disabled={state.busy || !pair.first || !pair.second} sx={{ mt: 0.25 }}>
          {state.busy ? 'Comparing…' : 'Compare'}
        </Button>
      </Box>
      {state.error && <Alert severity="error">{state.error}</Alert>}
      {result && !result.comparable && <Alert severity="info">{result.reason}</Alert>}
      {result?.comparable && (
        <Table size="small" aria-label="Utility comparison">
          <TableHead>
            <TableRow>
              <TableCell>Model</TableCell><TableCell align="right">{names[pair.first]}</TableCell>
              <TableCell align="right">{names[pair.second]}</TableCell><TableCell align="right">Change</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {result.rows.map((row) => (
              <TableRow key={row.key}>
                <TableCell>{row.label}</TableCell>
                <TableCell align="right">{score(row.first)}</TableCell>
                <TableCell align="right">{score(row.second)}</TableCell>
                <TableCell align="right">{changeText(row.change)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </Box>
  );
}
