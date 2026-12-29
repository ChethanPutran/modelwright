// Lineage and reproducibility (d21 "Lineage", /lineage?uri=<artifact>): the chain from what an artifact was made from
// to what was made from it, the producing run's reproducibility record and checks, and the comparison with a re-run.
import { useState } from 'react';
import { Alert, Box, Button, LinearProgress } from '@mui/material';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { Panel, cardHeadSx, cardTableSx, designPageSx, smallButtonSx } from '../../../components/ui';
import ActionNotice from '../../../components/ui/ActionNotice';
import CheckList from '../../../components/ui/CheckList';
import ComparisonTable from '../../../components/ui/ComparisonTable';
import KeyValueList from '../../../components/ui/KeyValueList';
import PageHeading from '../../../components/ui/PageHeading';
import useApiData from '../../../hooks/useApiData';
import usePlannedAction from '../../../hooks/usePlannedAction';
import { formatStamp } from '../../../utils/format';
import { compareRuns, downloadAuditBundle, getLineage, getRecord, listArtifacts, rerun } from '../api';
import { lineageChain, producingRun } from './chain';
import ArtifactStatus from './ArtifactStatus';
import LineageChain from './LineageChain';
import Can from '../../../components/ui/Can.jsx';

const INPUT_LABEL = {
  model_graph: 'Model graph', recipe: 'Recipe', dataset: 'Dataset', container_image: 'Container image',
  package_lock: 'Package lock', code_commit: 'Code commit',
};
const CHECK_RESULT = { good: 'Good', warning: 'Warning', failed: 'Failed' };
const signed = (v) => (v == null ? '—' : `${v > 0 ? '+' : v < 0 ? '−' : '±'}${Math.abs(v).toFixed(3)}`);
const values = (list) => (list.length ? list.map((v) => `${v.label} ${v.value}`).join(' · ') : 'Not recorded');
const lab = { fontSize: 12, color: 'text.secondary', lineHeight: 'normal' };
// An input's value as the record writes it: the label, then the content hash unless the reference already holds it.
const inputValue = (i) => (i.sha256 && !String(i.ref).includes(i.sha256)
  ? `${i.label} · sha256:${i.sha256}` : i.ref && i.ref !== i.label && String(i.ref).includes('@sha256') ? i.ref : i.label);

export default function Lineage() {
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const models = useApiData(() => listArtifacts('model_path').then((d) => d?.artifacts || []), 'models');
  const uri = params.get('uri') || models.data?.[0]?.uri || null;
  const graph = useApiData(() => uri && getLineage(uri), `lin|${uri}`);
  const runId = producingRun(graph.data, uri);
  const record = useApiData(() => runId && getRecord(runId), `rec|${runId}`);
  const rec = record.data;
  const other = rec?.reruns?.[0]?.execution_id || null;
  const comparison = useApiData(() => runId && other && compareRuns(runId, other), `cmp|${runId}|${other}`);
  const action = usePlannedAction();
  const [copied, setCopied] = useState(false);

  const chain = uri ? lineageChain(graph.data, uri) : [];
  const selected = chain.find((c) => c.selected);
  const deployed = chain.some((c) => c.kind === 'deployment');
  const open = (n) => {
    if (n.execution_id) navigate(`/dashboard?tab=runs&run=${encodeURIComponent(n.execution_id)}`);
    else if (n.kind === 'deployment') navigate('/deployments');
    else setParams({ uri: n.uri });
  };
  const cmp = comparison.data;

  const recordRows = rec ? [
    ...rec.inputs.map((i) => [INPUT_LABEL[i.kind] || i.kind, inputValue(i), { mono: true }]),
    ['Seeds', values(rec.seeds)],
    ['Deterministic mode', rec.deterministic == null ? 'Not recorded'
      : `${rec.deterministic ? 'On' : 'Off'} (cuDNN benchmark ${rec.cudnn_benchmark ? 'on' : 'off'})`],
    ['Hardware', rec.hardware ?? 'Not recorded'],
    ['Software', values(rec.software)],
    ['Started by', `${rec.started_by ? `${rec.started_by.name} · ` : ''}${formatStamp(rec.started_at)}`],
  ] : [];

  return (
    <Box sx={{ ...designPageSx(16, 20), display: 'flex', flexDirection: 'column', gap: '14px' }}>
      <PageHeading
        back={{ to: '/models', label: 'Models' }}
        title={selected ? `Lineage · ${selected.label}` : 'Lineage'}
        subtitle={selected ? `Everything that produced the model${deployed ? ' now in production' : ''}` : null}
      >
        <Button variant="outlined" disabled={!runId || action.busy} onClick={() => action.run(() => downloadAuditBundle(runId), null)}>
          Export Audit Bundle…
        </Button>
        <Can action="write" what="re-run a run"><Button
          variant="contained" disabled={!runId || action.busy} sx={{ px: '14px', fontWeight: 600, whiteSpace: 'nowrap' }}
          onClick={() => action.run(() => rerun(runId, { overrides: {}, deterministic: true, resume_from: null, reuse_completed_steps: false }), 'Deterministic re-run started.')}
        >
          Re-run with Determinism
        </Button></Can>
      </PageHeading>
      <ActionNotice notice={action.notice} onClose={action.clear} />
      {(models.loading || graph.loading) && <LinearProgress />}
      {graph.error && <Alert severity="error">{graph.error}</Alert>}
      {!models.loading && !uri && <Alert severity="info">No trained model yet. Lineage appears here once a run stores a model.</Alert>}

      {uri && <ArtifactStatus uri={uri} />}
      {uri && (
        <Panel variant="card" headerSx={cardHeadSx} title="Lineage" actions={<Box component="span" sx={lab}>newest on the left · click a step to open it</Box>}>
          <LineageChain items={chain} onOpen={open} />
        </Panel>
      )}

      {rec && (
        <Box sx={{ display: 'grid', gap: '14px', gridTemplateColumns: { xs: 'minmax(0, 1fr)', sm: 'minmax(0, 1.3fr) minmax(0, 1fr)' }, alignItems: 'start' }}>
          <Panel
            variant="card"
            headerSx={cardHeadSx}
            title={`Run record · #${rec.run_number}`}
            actions={(
              <Button variant="outlined" sx={smallButtonSx} onClick={() => { navigator.clipboard?.writeText(JSON.stringify(rec, null, 2)); setCopied(true); }}>
                {copied ? 'Copied' : 'Copy as JSON'}
              </Button>
            )}
          >
            <KeyValueList look="grid" labelWidth={150} rows={recordRows} />
          </Panel>
          <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
            <Panel variant="card" headerSx={cardHeadSx} title="Reproducibility checks">
              <CheckList look="rows" items={rec.checks.map((c) => ({ id: c.id, status: c.status, title: c.title, detail: c.detail, result: CHECK_RESULT[c.status] }))} />
            </Panel>
            {cmp && (
              <Panel variant="card" headerSx={cardHeadSx} title={`Earlier re-run · #${cmp.other_run_number}`}>
                <ComparisonTable
                  ariaLabel="Metrics of the run and its re-run"
                  labelHeader="Metric"
                  sx={cardTableSx}
                  labelColor="text.primary"
                  columns={[{ key: 'a', label: `#${cmp.run_number}` }, { key: 'b', label: `#${cmp.other_run_number}` }, { key: 'd', label: 'Diff' }]}
                  rows={cmp.metrics.map((m) => ({ key: m.name, label: m.label, values: { a: m.value?.toFixed(3), b: m.other_value?.toFixed(3), d: signed(m.diff) } }))}
                />
                <Box component="span" sx={{ fontSize: 12, lineHeight: 'normal', color: cmp.matched ? 'success.main' : 'warning.main' }}>
                  {`${cmp.matched ? '●' : '▲'} ${cmp.matched ? 'Matched' : 'Differs'} within tolerance (±${cmp.tolerance})`}
                </Box>
              </Panel>
            )}
          </Box>
        </Box>
      )}
      {record.error && <Alert severity="warning">{record.error}</Alert>}
    </Box>
  );
}
