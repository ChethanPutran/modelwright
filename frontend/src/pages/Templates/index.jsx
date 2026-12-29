// Pipeline template gallery (redesign screen "Templates"): cards filtered by modality and search, and an inspector for
// the selected template with its pipeline, what to provide and the estimated cost. Everything shown comes from
// GET /pipelines/templates. Use Template creates a new project from it; Open Preview loads the stages onto the pipeline canvas.
import { useMemo, useState } from 'react';
import { Alert, Box, Button, InputBase, LinearProgress, Typography } from '@mui/material';
import { useNavigate } from 'react-router-dom';
import { DesignIcon, InspectorPane, SegmentedControl, useConfirm } from '../../components/ui';
import PageHeading from '../../components/ui/PageHeading';
import MediaCard from '../../components/ui/MediaCard.jsx';
import StepNumber from '../../components/ui/StepNumber.jsx';
import { useApiData } from '../../hooks/useApiData';
import { readPersistentState, writePersistentState } from '../../hooks/usePersistentState';
import { runAction } from '../../utils/plannedAction';
import { rehydrateJobs } from '../../utils/rehydrateJobs';
import { listTemplates, instantiateTemplate } from './api';
import Can from '../../components/ui/Can.jsx';
import { newProjectPath } from '../../services/project.js';

// Card header tints, by position; unavailable templates are grey (presentation only).
const TINTS = ['#5E9BF0', '#6FBF8E', '#B08AD9', '#9C7BD0', '#F0A85E', '#7FB7C9'];
const OFF_TINT = '#AEB4BE';
const ALL = 'all';
const BUILDER_KEY = 'builder.pipeline';

const matches = (t, q) =>
  !q || [t.name, t.summary, t.description, ...(t.tags || []), ...(t.steps || []).map((s) => s.label)]
    .some((s) => String(s || '').toLowerCase().includes(q));

const tagText = (t) => (t.disabled && t.disabled_reason ? `${t.modality_label} · ${t.disabled_reason.toLowerCase()}` : t.modality_label);

function TemplateCard({ template, index, selected, onSelect }) {
  return (
    <MediaCard
      tint={template.disabled ? OFF_TINT : TINTS[index % TINTS.length]}
      fade="CC"
      headerSx={{ height: 84, alignItems: 'center', justifyContent: 'center', p: 0, gap: '6px' }}
      title={template.name}
      badge={(
        <Box component="span" sx={{ fontSize: 11, lineHeight: 'normal', px: '6px', py: '1px', borderRadius: '4px', bgcolor: 'gridline', color: 'text.secondary', whiteSpace: 'nowrap' }}>
          {tagText(template)}
        </Box>
      )}
      description={template.summary}
      bodySx={{ gap: '4px' }}
      disabled={template.disabled}
      selected={selected}
      onClick={onSelect}
    >
      <DesignIcon name={template.icon} size={26} color="common.white" sx={{ mr: '4px' }} />
      {template.chips.map((chip) => (
        <Box key={chip} component="span" sx={{ px: '7px', py: '3px', borderRadius: '5px', bgcolor: 'rgba(255,255,255,0.92)', fontSize: 10, fontWeight: 600, lineHeight: 'normal', color: '#1D1D1F' }}>
          {chip}
        </Box>
      ))}
    </MediaCard>
  );
}

const Section = ({ children }) => <Typography sx={{ fontSize: 11, fontWeight: 600, color: 'text.secondary', lineHeight: 1.45 }}>{children}</Typography>;

function FlowRow({ n, label, kind }) {
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
      <StepNumber n={n} size={20} state="tint" />
      <Box component="span" sx={{ flexGrow: 1 }}>{label}</Box>
      {kind && <Typography component="span" sx={{ fontSize: 11, color: 'text.secondary' }}>{kind}</Typography>}
    </Box>
  );
}

function TemplateDetail({ template, onUse, onPreview, busy }) {
  const flow = [
    ...(template.source ? [{ key: 'source', label: template.source, kind: 'data' }] : []),
    ...template.steps.map((s) => ({ key: s.key, label: s.label, kind: s.kind })),
  ];
  return (
    <InspectorPane title={template.name} bodySx={{ display: 'flex', flexDirection: 'column', gap: '12px', fontSize: 12, lineHeight: 1.45 }}>
      <span>{template.description}</span>
      <Section>Pipeline</Section>
      {flow.map((f, i) => <FlowRow key={f.key} n={i + 1} label={f.label} kind={f.kind} />)}
      {template.provide && (<><Section>You provide</Section><span>{template.provide}</span></>)}
      {template.estimate && (<><Section>Estimated cost</Section><span>{template.estimate}</span></>)}
      {template.disabled && template.disabled_reason && <Alert severity="info">{template.disabled_reason}</Alert>}
      <Box sx={{ display: 'flex', gap: 1, pt: '3px' }}>
        <Can action="write" what="create from a template"><Button variant="contained" onClick={onUse} disabled={busy || template.disabled} sx={{ px: '14px' }}>Use Template</Button></Can>
        <Button variant="outlined" onClick={onPreview} disabled={busy || template.disabled}>Open Preview</Button>
      </Box>
    </InspectorPane>
  );
}

export default function Templates() {
  const navigate = useNavigate();
  const { data, error, loading } = useApiData(listTemplates);
  const [query, setQuery] = useState('');
  const [modality, setModality] = useState(ALL);
  const [selectedId, setSelectedId] = useState(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState(null);
  const [confirm, confirmDialog] = useConfirm();

  const templates = useMemo(() => data?.templates ?? [], [data]);
  const filters = [{ id: ALL, label: 'All' }, ...(data?.modalities ?? [])];
  const q = query.trim().toLowerCase();
  const shown = useMemo(
    () => templates.filter((t) => (modality === ALL || t.modality === modality) && matches(t, q)),
    [templates, modality, q],
  );
  const selected = shown.find((t) => t.id === selectedId) || shown[0] || null;

  const preview = async () => {
    const current = readPersistentState(BUILDER_KEY, [], Array.isArray);
    if (current.length && !(await confirm({
      title: 'Replace the pipeline canvas?',
      message: `Its ${current.length} stages are replaced with "${selected.name}".`,
      confirmLabel: 'Replace', destructive: true,
    }))) return;
    setBusy(true);
    const outcome = await runAction(() => instantiateTemplate(selected.id));
    if (!outcome.data) {
      setBusy(false);
      setNotice(outcome);
      return;
    }
    // Register a job for each stage, as an imported pipeline does, so the canvas can run them.
    const stages = await rehydrateJobs(outcome.data.stages.map((s) => ({ ...s, status: 'pending' })));
    writePersistentState(BUILDER_KEY, stages);
    navigate('/dashboard?tab=builder');
  };

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
      {confirmDialog}
      <PageHeading title="Templates">
        <InputBase
          placeholder="Search templates"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          inputProps={{ 'aria-label': 'Search templates' }}
          sx={{
            width: 188, height: 28, px: 1, fontSize: 12, border: 1, borderColor: 'line.frame', borderRadius: '5px',
            '& input': { p: 0 }, '& input::placeholder': { color: 'text.tertiary', opacity: 1 },
          }}
        />
      </PageHeading>
      {/* On the page, not in the toolbar: one filter per data type does not fit beside the title. */}
      {filters.length > 2 && (
        <SegmentedControl variant="pill" options={filters} value={modality} onChange={setModality} ariaLabel="Data type"
          sx={{ alignSelf: 'flex-start', flexWrap: 'wrap' }} />
      )}

      {(loading || busy) && <LinearProgress />}
      {error && <Alert severity="error">Could not load the templates: {error.split('\n')[0].slice(0, 160)}</Alert>}
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}

      <Box sx={{ display: 'grid', gap: '14px', alignContent: 'start', gridTemplateColumns: 'repeat(auto-fill, minmax(250px, 1fr))' }}>
        {shown.map((t, i) => (
          <TemplateCard key={t.id} template={t} index={i} selected={selected?.id === t.id} onSelect={() => setSelectedId(t.id)} />
        ))}
        {!loading && !error && shown.length === 0 && (
          <Typography variant="body2" sx={{
            color: "text.secondary"
          }}>
            {templates.length ? 'No template matches the filters.' : 'No templates yet.'}
          </Typography>
        )}
      </Box>
      {selected && <TemplateDetail template={selected} onUse={() => navigate(newProjectPath(selected.id))} onPreview={preview} busy={busy} />}
    </Box>
  );
}
