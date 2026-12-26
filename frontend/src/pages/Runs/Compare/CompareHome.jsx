// The Compare screen's start (/compare): the project's saved comparisons and experiments, and "Compare new", which asks what to compare.
// A comparison holds runs of one kind, so the choice is the kind (training, evaluation, ...) among the kinds that have
// runs; then only runs of that kind are offered.
import { useState } from 'react';
import { Alert, Box, Button, ButtonBase, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { useNavigate } from 'react-router-dom';
import { Panel, StatusDot, useConfirm } from '../../../components/ui';
import PageHeading from '../../../components/ui/PageHeading';
import Can from '../../../components/ui/Can.jsx';
import ActionButton from '../../../components/ui/ActionButton.jsx';
import { DeleteOutline } from '@mui/icons-material';
import useApiData from '../../../hooks/useApiData';
import { deleteComparison, listComparisons, listExperiments, listRuns } from '../api';
import { KIND_LABELS } from '../RunsView/runKinds';
import { comparableKinds, comparePath, experimentPath, savedPath } from './compareKinds';
import { LIST_PANEL_BODY_SX } from '../../../components/ui/tableStyles';

const when = (iso) => new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });

const ELLIPSIS = { overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' };

export default function CompareHome({ runs: known = null }) {
  const navigate = useNavigate();
  const [confirm, confirmDialog] = useConfirm();
  const [choosing, setChoosing] = useState(false);
  const [error, setError] = useState(null);
  const saved = useApiData(() => listComparisons(), 'saved-comparisons');
  const runs = useApiData(() => (known ? Promise.resolve(known) : listRuns(100)), 'runs-for-kinds');
  const experiments = useApiData(() => listExperiments(), 'experiments');
  const kinds = comparableKinds(runs.data);
  const items = saved.data || [];

  const remove = async (c) => {
    const ok = await confirm({ title: `Delete “${c.name}”?`, message: 'The runs are not deleted, only this saved comparison.', confirmLabel: 'Delete', destructive: true });
    if (!ok) return;
    try {
      await deleteComparison(c.id);
      saved.reload();
    } catch (e) {
      setError(e?.detail || e?.message || 'The comparison could not be deleted');
    }
  };

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px', lineHeight: 'normal' }}>
      <PageHeading title="Compare" subtitle="Saved comparisons, or compare runs of one kind side by side">
        <Can action="read" what="compare runs"><Button variant="contained" onClick={() => setChoosing((v) => !v)}>Compare new</Button></Can>
      </PageHeading>
      {confirmDialog}
      {(saved.loading || runs.loading) && <LinearProgress />}
      {error && <Alert severity="error" onClose={() => setError(null)}>{error}</Alert>}
      {saved.error && <Alert severity="error">{saved.error}</Alert>}

      {choosing && (
        <Panel title="What do you want to compare?" bodySx={{ p: '10px 14px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
          <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>Runs of different kinds cannot be compared with each other, so pick the kind first.</Typography>
          {!kinds.length && !runs.loading && <Typography sx={{ fontSize: 12 }}>There are no runs yet.</Typography>}
          <Box sx={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
            {kinds.map((k) => (
              <ButtonBase key={k.id} onClick={() => navigate(comparePath(k.id))} sx={{ p: '8px 14px', border: 1, borderColor: 'divider', borderRadius: '8px', fontSize: 13, gap: '8px' }}>
                {k.label}<Box component="span" sx={{ color: 'text.secondary', fontSize: 11 }}>{`${k.count} run${k.count === 1 ? '' : 's'}`}</Box>
              </ButtonBase>
            ))}
          </Box>
        </Panel>
      )}

      <Panel title="Saved comparisons" bodySx={LIST_PANEL_BODY_SX}>
        {!saved.loading && !items.length ? (
          <Typography sx={{ p: '4px 14px 10px', fontSize: 12, color: 'text.secondary' }}>
            No saved comparisons yet. Press Compare new, pick the runs and choose Save comparison.
          </Typography>
        ) : (
          <Table size="small" aria-label="Saved comparisons">
            <TableHead><TableRow><TableCell>Name</TableCell><TableCell>Kind</TableCell><TableCell align="right">Runs</TableCell><TableCell>Saved</TableCell><TableCell /></TableRow></TableHead>
            <TableBody>
              {items.map((c) => (
                <TableRow key={c.id} hover tabIndex={0} role="link" aria-label={`Open ${c.name}`} sx={{ cursor: 'pointer' }}
                          onClick={() => navigate(savedPath(c))} onKeyDown={(e) => { if (e.key === 'Enter') navigate(savedPath(c)); }}>
                  <TableCell sx={{ fontWeight: 600, maxWidth: 280, ...ELLIPSIS }} title={c.name}>{c.name}</TableCell>
                  <TableCell>{c.experiment_id ? 'Experiment' : KIND_LABELS[c.kind] || c.kind}</TableCell>
                  <TableCell align="right">{c.experiment_id ? '—' : c.run_ids.length}</TableCell>
                  <TableCell>{`${when(c.created_at)}${c.created_by?.name ? ` · ${c.created_by.name}` : ''}`}</TableCell>
                  <TableCell align="right">
                    <Can action="write" what="delete a comparison">
                      <ActionButton icon={DeleteOutline} label="Delete…" color="error" aria-label={`Delete ${c.name}`} onClick={(e) => { e.stopPropagation(); remove(c); }} />
                    </Can>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Panel>

      {experiments.error && <Alert severity="error">{experiments.error}</Alert>}
      {(experiments.data?.items || []).length > 0 && (
        <Panel title="Experiments" bodySx={LIST_PANEL_BODY_SX}>
          <Table size="small" aria-label="Experiments">
            <TableHead><TableRow><TableCell>Name</TableCell><TableCell>Models</TableCell><TableCell align="right">Runs</TableCell><TableCell>Status</TableCell><TableCell>Started</TableCell></TableRow></TableHead>
            <TableBody>
              {experiments.data.items.map((e) => (
                <TableRow key={e.id} hover tabIndex={0} role="link" aria-label={`Open ${e.name}`} sx={{ cursor: 'pointer' }}
                          onClick={() => navigate(experimentPath(e.id))} onKeyDown={(ev) => { if (ev.key === 'Enter') navigate(experimentPath(e.id)); }}>
                  <TableCell sx={{ fontWeight: 600, maxWidth: 280, ...ELLIPSIS }} title={e.name}>{e.name}</TableCell>
                  <TableCell sx={{ maxWidth: 320, ...ELLIPSIS }} title={e.arms.join(', ')}>{e.arms.join(', ')}</TableCell>
                  <TableCell align="right">{`${e.runs_completed} of ${e.runs_total}`}</TableCell>
                  <TableCell><StatusDot status={e.status} /></TableCell>
                  <TableCell>{when(e.created_at)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </Panel>
      )}
    </Box>
  );
}
