// A finished run's report (D25 §6, §9.5): what was generated, kept and dropped by each verifier, the label counts and
// the dataset's splits, and (D25 phase 3) fidelity to a real dataset, the utility check and a spot-check grid.
import { useEffect, useState } from 'react';
import { Alert, Box, LinearProgress, Typography } from '@mui/material';
import { HorizontalBars, StatTile } from '../../components/ui';
import { errorText } from '../../utils/plannedAction';
import { getReport } from './api';
import FidelityPanel from './FidelityPanel.jsx';
import TextFidelityPanel from './TextFidelityPanel.jsx';
import { generationText } from './generatorDocument';
import SpotCheckGrid from './SpotCheckGrid.jsx';
import UtilityPanel from './UtilityPanel.jsx';

export default function ReportTab({ generatorId, executionId, revision, labelColumn, onExcluded }) {
  const [state, setState] = useState({ loading: Boolean(executionId), report: null, error: null });
  useEffect(() => {
    if (!executionId) return undefined;
    let cancelled = false;
    getReport(generatorId, executionId)
      .then((report) => { if (!cancelled) setState({ loading: false, report, error: null }); })
      .catch((e) => { if (!cancelled) setState({ loading: false, report: null, error: errorText(e) }); });
    return () => { cancelled = true; };
  }, [generatorId, executionId]);

  if (!executionId) return <Typography sx={{ fontSize: 13, color: 'text.secondary' }}>Pick a finished run in Runs to see its report.</Typography>;
  if (state.loading) return <LinearProgress />;
  if (state.error) return <Alert severity="error">{state.error}</Alert>;
  const r = state.report;
  const funnel = r.funnel || { generated: r.rows_kept, kept: r.rows_kept, dropped: {} };
  const dropped = Object.entries(funnel.dropped || {});
  const labels = Object.entries(r.verifier_metrics?.balance?.label_counts || {});
  const splits = Object.entries(r.splits || {});
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
      <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>
        {`Run ${r.run_number ?? ''} · revision r${r.revision ?? '?'} · seed ${r.seed ?? '?'} · ${r.dataset_name} ${r.dataset_version || ''}`}
      </Typography>
      <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', gap: 1 }}>
        <StatTile dense label="Generated" value={funnel.generated?.toLocaleString() ?? '—'} />
        <StatTile dense label="Kept" value={funnel.kept?.toLocaleString() ?? '—'} />
        <StatTile dense label="Dropped" value={(funnel.generated - funnel.kept).toLocaleString()} />
        <StatTile dense label="Kept share" value={funnel.generated ? `${Math.round((100 * funnel.kept) / funnel.generated)}%` : '—'} />
      </Box>
      {r.generation && (
        <Typography sx={{ fontSize: 12 }} aria-label="Generation">{`Generation: ${generationText(r.generation)}`}</Typography>
      )}
      {dropped.length > 0 && (
        <Box>
          <Typography sx={{ fontSize: 13, fontWeight: 600, mb: 1 }}>Dropped, by verifier and reason</Typography>
          <HorizontalBars ariaLabel="Dropped rows by reason" items={dropped.map(([k, n]) => ({ key: k, label: k, value: n, display: n.toLocaleString() }))} />
        </Box>
      )}
      {labels.length > 0 && (
        <Box>
          <Typography sx={{ fontSize: 13, fontWeight: 600, mb: 1 }}>Rows per label</Typography>
          <HorizontalBars ariaLabel="Rows per label" items={labels.map(([k, n]) => ({ key: k, label: k, value: n, display: n.toLocaleString() }))} />
        </Box>
      )}
      {splits.length > 0 && (
        <Typography sx={{ fontSize: 12 }}>{`Splits: ${splits.map(([k, n]) => `${k} ${n.toLocaleString()}`).join(' · ')}`}</Typography>
      )}
      <FidelityPanel metrics={r.verifier_metrics?.fidelity} />
      <TextFidelityPanel metrics={r.verifier_metrics?.text_fidelity} />
      {r.dataset_id && r.schema?.length > 0 && !r.schema.some((c) => c.role === 'image') && (
        <>
          <UtilityPanel generatorId={generatorId} executionId={executionId} ownDatasetId={r.dataset_id} saved={r.utility} labelColumn={labelColumn}
            onEvaluated={(utility) => setState((s) => ({ ...s, report: { ...s.report, utility } }))} />
          <SpotCheckGrid generatorId={generatorId} executionId={executionId} revision={revision} onExcluded={onExcluded} />
        </>
      )}
      {r.exclusions > 0 && <Typography sx={{ fontSize: 12 }}>{`${r.exclusions.toLocaleString()} rows are excluded from this generator's runs.`}</Typography>}
    </Box>
  );
}
