// "Alert Rules…": the deployment's alert rules; thresholds, duration and on/off are edited in place, rules are added
// (the metrics and their starting values come from GET .../alert-rules/options) or deleted, and the list is saved as a
// whole (PUT .../alert-rules; saving an empty list brings the defaults back).
import { useCallback, useState } from 'react';
import {
  Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, MenuItem, Select, Switch, Table, TableBody, TableCell,
  TableHead, TableRow, TextField,
} from '@mui/material';
import { useApiData } from '../../hooks/useApiData';
import { runAction } from '../../utils/plannedAction';
import { keyLabel } from '../../utils/metricFormat';
import { getAlertRuleOptions, getAlertRules, saveAlertRules } from './api';
import Can from '../../components/ui/Can.jsx';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined } from '@mui/icons-material';

function RulesEditor({ deploymentId, initial, options, onClose }) {
  const [rules, setRules] = useState(initial);
  const [notice, setNotice] = useState(null);
  const [metric, setMetric] = useState('');
  const set = (i, patch) => setRules((all) => all.map((r, k) => (k === i ? { ...r, ...patch } : r)));
  const remove = (i) => setRules((all) => all.filter((_, k) => k !== i));
  const add = () => {
    const o = options.metrics.find((m) => m.metric === metric);
    if (!o) return;
    setRules((all) => [...all, { rule_id: null, metric: o.metric, feature: null, threshold: o.threshold, for_minutes: o.for_minutes, severity: o.severity, enabled: true }]);
    setMetric('');
  };
  const save = async () => {
    setNotice(await runAction(() => saveAlertRules(deploymentId, rules), 'Alert rules saved.'));
  };
  const small = { '& .MuiInputBase-input': { py: 0.5, fontSize: 12 } };
  return (
    <>
      <DialogContent dividers>
        {notice && <Alert severity={notice.severity} sx={{ mb: 1.5 }}>{notice.text}</Alert>}
        <Table size="small" aria-label="Alert rules">
          <TableHead>
            <TableRow>
              <TableCell>Metric</TableCell>
              <TableCell>Input</TableCell>
              <TableCell>Threshold</TableCell>
              <TableCell title="Each check measures the last this many minutes as one window">Window (min)</TableCell>
              <TableCell>Severity</TableCell>
              <TableCell>On</TableCell>
              <TableCell />
            </TableRow>
          </TableHead>
          <TableBody>
            {rules.map((r, i) => (
              <TableRow key={r.rule_id || i}>
                <TableCell>{options.metrics.find((m) => m.metric === r.metric)?.label || keyLabel(r.metric)}</TableCell>
                <TableCell>{r.feature || 'any'}</TableCell>
                <TableCell>
                  <TextField size="small" type="number" value={r.threshold} sx={{ width: 90, ...small }}
                             onChange={(e) => set(i, { threshold: Number(e.target.value) })} />
                </TableCell>
                <TableCell>
                  <TextField size="small" type="number" value={r.for_minutes} sx={{ width: 70, ...small }}
                             onChange={(e) => set(i, { for_minutes: Number(e.target.value) })} />
                </TableCell>
                <TableCell>
                  <Select size="small" value={r.severity} sx={{ fontSize: 12, ...small }} inputProps={{ 'aria-label': `Severity of rule ${i + 1}` }}
                          onChange={(e) => set(i, { severity: e.target.value })}>
                    {options.severities.map((v) => <MenuItem key={v} value={v}>{keyLabel(v)}</MenuItem>)}
                  </Select>
                </TableCell>
                <TableCell><Switch size="small" checked={r.enabled} onChange={(e) => set(i, { enabled: e.target.checked })} /></TableCell>
                <TableCell><ActionButton icon={DeleteOutlineOutlined} label="Delete" color="error" aria-label={`Delete rule ${i + 1}`} onClick={() => remove(i)}/></TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
        <Box sx={{ display: 'flex', gap: 1, alignItems: 'center', mt: 1.5 }}>
          <Select size="small" displayEmpty value={metric} sx={{ minWidth: 220, fontSize: 12 }} inputProps={{ 'aria-label': 'Metric of the new rule' }}
                  onChange={(e) => setMetric(e.target.value)} renderValue={(v) => (v ? options.metrics.find((m) => m.metric === v)?.label : 'Choose a metric…')}>
            {options.metrics.map((m) => <MenuItem key={m.metric} value={m.metric}>{m.label}</MenuItem>)}
          </Select>
          <Button variant="outlined" size="small" disabled={!metric} onClick={add}>Add rule</Button>
        </Box>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Close</Button>
        <Can action="deploy" what="change alert rules"><Button variant="contained" onClick={save}>Save</Button></Can>
      </DialogActions>
    </>
  );
}

export default function AlertRulesDialog({ deploymentId, open, onClose }) {
  const loader = useCallback(
    () => (open ? Promise.all([getAlertRules(deploymentId), getAlertRuleOptions(deploymentId)]) : Promise.resolve(null)),
    [open, deploymentId],
  );
  const { data: loaded, error } = useApiData(loader);
  const data = loaded?.[0];
  return (
    <Dialog open={open} onClose={onClose} maxWidth="md" fullWidth>
      <DialogTitle sx={{ fontSize: 15 }}>Alert rules</DialogTitle>
      {error && <DialogContent><Alert severity="error">{error}</Alert></DialogContent>}
      {data && <RulesEditor key={data.length} deploymentId={deploymentId} initial={data} options={loaded[1]} onClose={onClose} />}
    </Dialog>
  );
}
