// A pipeline page (D22 §7.2): one saved pipeline with its revisions, the recipes its steps name, its runs, the sweeps
// of those recipes, the automations that start or watch it, and what its newest run produced with each artifact's status.
// /pipelines lists the project's saved pipelines; /pipelines/:pipelineId opens one.
import { Alert, Box, Button, LinearProgress, Link, Typography } from '@mui/material';
import { Link as RouterLink, useNavigate, useParams } from 'react-router-dom';
import PageHeading from '../../components/ui/PageHeading';
import MasterList from '../../components/ui/MasterList';
import { statusLabel } from '../../components/ui/status';
import { MONO_STACK } from '../../components/Theme';
import useApiData from '../../hooks/useApiData';
import ArtifactStatus from '../Runs/Lineage/ArtifactStatus';
import { getPipelineOverview, listPipelines } from './api';

const baseName = (p) => String(p).split(/[\\/]/).filter(Boolean).pop();

function Section({ title, empty, children, count }) {
  return (
    <Box sx={{ border: 1, borderColor: 'divider', borderRadius: '10px', p: '12px 14px' }}>
      <Typography sx={{ fontSize: 13, fontWeight: 600, mb: 0.5 }}>{title}{count ? ` (${count})` : ''}</Typography>
      {count ? children : <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{empty}</Typography>}
    </Box>
  );
}

const Row = ({ children }) => <Box sx={{ fontSize: 12, py: '3px', display: 'flex', gap: 1, alignItems: 'baseline', flexWrap: 'wrap' }}>{children}</Box>;

function PipelineDetail({ pipelineId }) {
  const navigate = useNavigate();
  const found = useApiData(() => getPipelineOverview(pipelineId), `pipeline-page|${pipelineId}`);
  const p = found.data;
  if (found.error) return <Alert severity="error">{found.error}</Alert>;
  if (!p) return <LinearProgress />;
  const latest = p.runs[0];
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5, minWidth: 0, lineHeight: 'normal' }}>
      <PageHeading
        title={p.name}
        subtitle={`Revision ${p.revision} · ${p.nodes.length} step${p.nodes.length === 1 ? '' : 's'}: ${p.nodes.map((n) => n.name || n.id).join(' → ')}`}
      >
        <Button variant="outlined" onClick={() => navigate(`/dashboard?pipeline=${encodeURIComponent(p.id)}`)}>Open on the canvas</Button>
      </PageHeading>

      <Section title="Recipes" count={p.recipes.length} empty="No step names a recipe; steps run on their own settings and stage defaults.">
        {p.recipes.map((r) => (
          <Row key={`${r.node}|${r.id}`}>
            <Link component={RouterLink} to={`/recipes/${encodeURIComponent(r.id)}`} underline="none">{r.name || r.id}</Link>
            <span>on {r.node_name || r.node}</span>
            <span>{r.pinned_revision === 'latest' ? 'follows the latest revision' : `pinned to revision ${r.pinned_revision}`}</span>
          </Row>
        ))}
      </Section>

      <Section title="Runs" count={p.runs.length} empty="This pipeline has not run yet.">
        {p.runs.map((r) => (
          <Row key={r.execution_id}>
            <b>#{r.run_number ?? '—'}</b>
            <span>{statusLabel(r.status)}</span>
            {r.pipeline_revision != null && <span>revision {r.pipeline_revision}</span>}
            {r.recipe?.id && <span>recipe revision {r.recipe.revision ?? '?'}</span>}
            <Link component={RouterLink} to="/dashboard?tab=runs" underline="none">Open</Link>
            {latest && r !== latest && (
              <Link component={RouterLink} to={`/compare?runs=${encodeURIComponent(r.execution_id)},${encodeURIComponent(latest.execution_id)}`} underline="none">Compare with latest</Link>
            )}
          </Row>
        ))}
      </Section>

      <Section title="Artifacts of the newest run" count={p.artifacts.length} empty="The newest run wrote no files, or there is no run yet.">
        {p.artifacts.map((a) => (
          <Box key={a.uri} sx={{ mb: 0.5 }}>
            <Row><span>{a.step}</span><Box component="span" sx={{ fontFamily: MONO_STACK }}>{baseName(a.uri)}</Box><span>{String(a.kind).replace(/_/g, ' ')}</span></Row>
            <ArtifactStatus uri={a.uri} quiet />
          </Box>
        ))}
      </Section>

      <Section title="Sweeps" count={p.sweeps.length} empty="No sweep of this pipeline's recipes.">
        {p.sweeps.map((s) => (
          <Row key={s.id}><Link component={RouterLink} to={`/sweeps/${encodeURIComponent(s.id)}`} underline="none">{s.name || s.id}</Link><span>{statusLabel(s.status)}</span></Row>
        ))}
      </Section>

      <Section title="Automations" count={p.automations.length} empty="No automation starts or watches this pipeline.">
        {p.automations.map((a) => (
          <Row key={a.id}><Link component={RouterLink} to="/automations" underline="none">{a.name || a.id}</Link><span>{a.enabled ? 'on' : 'off'}</span></Row>
        ))}
      </Section>

      <Section title="Revisions" count={p.revisions.length} empty="Revisions saved before they were kept cannot be listed.">
        {p.revisions.map((r) => (
          <Row key={r.revision}><b>{r.revision}</b><span>{r.name}</span><span>{r.saved_at ? new Date(r.saved_at).toLocaleString() : ''}</span></Row>
        ))}
      </Section>
    </Box>
  );
}

export default function Pipelines() {
  const { pipelineId } = useParams();
  const navigate = useNavigate();
  const list = useApiData(listPipelines, 'pipelines|list');
  const items = Array.isArray(list.data) ? list.data : [];
  const selected = pipelineId || items[0]?.id || null;
  return (
    <Box sx={{ minWidth: 0 }}>
      <MasterList
        title="Pipelines"
        loading={list.loading}
        items={items.map((d) => ({
          id: d.id,
          primary: d.name,
          secondary: d.last_run ? `● ${statusLabel(d.last_run.status)} · #${d.last_run.run_number}` : `${d.nodes} steps · not run yet`,
        }))}
        selectedId={selected}
        onSelect={(id) => navigate(`/pipelines/${encodeURIComponent(id)}`)}
        empty="No saved pipelines yet. Build one on the canvas and run it."
      />
      {list.error && <Alert severity="error">{list.error}</Alert>}
      {selected && <PipelineDetail key={selected} pipelineId={selected} />}
    </Box>
  );
}
