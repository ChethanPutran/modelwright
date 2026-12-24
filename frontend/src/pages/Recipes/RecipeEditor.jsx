// One training recipe (d21 "TrainingRecipe"): its settings as the backend's form (GET /recipes/{id}/form) or as YAML
// rendered by the backend, the estimate in the side pane, Save (a new revision) and Run. A past revision (?revision=,
// linked from a run) is shown read only, with a way back to the latest and Restore (save it as the newest revision).
import { useState } from 'react';
import { Alert, Box, Button, InputBase, LinearProgress, Typography } from '@mui/material';
import { useNavigate, useSearchParams } from 'react-router-dom';
import ActionNotice from '../../components/ui/ActionNotice';
import PageHeading from '../../components/ui/PageHeading';
import SegmentedControl from '../../components/ui/SegmentedControl';
import { MONO_STACK } from '../../components/Theme';
import useApiData from '../../hooks/useApiData';
import usePlannedAction from '../../hooks/usePlannedAction';
import { estimateRecipe, getDatasetColumns, getRecipe, getRecipeForm, runRecipe, saveRecipe } from './api';
import EstimatePanel from './EstimatePanel';
import UsedByPipelines from './UsedByPipelines';
import RecipeCheckPanel from './RecipeCheckPanel';
import RecipeStagesPanel, { StageCard } from './RecipeStagesPanel';
import RecipeForm from './RecipeForm';
import Can from '../../components/ui/Can.jsx';
import { isPastRevision, restoreBody, revisionChoices } from './recipeRevision';

const VIEWS = [{ id: 'form', label: 'Form' }, { id: 'yaml', label: 'YAML' }];
const BINDINGS = ['name', 'model_graph_id', 'graph_revision', 'model_name', 'dataset_id', 'dataset_version'];

export default function RecipeEditor({ recipeId, revision = '' }) {
  const navigate = useNavigate();
  const [, setParams] = useSearchParams();
  const recipe = useApiData(() => getRecipe(recipeId, revision), `recipe|${recipeId}|${revision}`);
  const form = useApiData(() => getRecipeForm(recipeId, revision), `recipe-form|${recipeId}|${revision}`);
  const r = recipe.data;
  const past = isPastRevision(r);
  const openRevision = (n) => setParams((p) => {
    const next = new URLSearchParams(p);
    if (n && Number(n) !== r?.current_revision) next.set('revision', String(n)); else next.delete('revision');
    return next;
  });
  // The columns of the bound dataset: what a setting that names a column (the target) can choose from.
  const datasetId = r?.dataset_id || null;
  const datasetVersion = r?.dataset_version || null;
  const columns = useApiData(() => (datasetId ? getDatasetColumns(datasetId, datasetVersion) : null), datasetId ? `recipe-columns|${datasetId}|${datasetVersion}` : null).data;
  const [view, setView] = useState('form');
  const [edits, setEdits] = useState(null);
  const [yamlEdit, setYamlEdit] = useState(null);
  const [stageEdits, setStageEdits] = useState(null);
  const [unusedStages, setUnusedStages] = useState([]);
  const stages = stageEdits ?? (r?.stages || {});
  const settings = edits ?? (r?.settings || {});
  // The estimate follows unsaved form values; null asks for the saved revision (a past one sends its own settings).
  const estimating = edits ?? (past ? r.settings : null);
  const estimate = useApiData(() => estimateRecipe(recipeId, estimating), `est|${recipeId}|${JSON.stringify(estimating)}`);
  const action = usePlannedAction();

  const bindings = r ? Object.fromEntries(BINDINGS.map((k) => [k, r[k] ?? null])) : {};

  const save = async () => {
    const body = view === 'yaml' && yamlEdit !== null ? { ...bindings, settings: null, yaml: yamlEdit, stages } : { ...bindings, settings, yaml: null, stages };
    const saved = await action.run(() => saveRecipe(recipeId, body), (res) => `Saved as revision ${res.revision}.`);
    if (saved) { setEdits(null); setYamlEdit(null); setStageEdits(null); recipe.reload(); }
  };
  const restore = async () => {
    const saved = await action.run(() => saveRecipe(recipeId, restoreBody(r, BINDINGS)), (res) => `Restored as revision ${res.revision}.`);
    if (saved) openRevision(null);
  };
  const run = async () => {
    const accepted = await action.run(() => runRecipe(recipeId, { compute_target_id: null, evaluate: true }), 'Run started.');
    if (accepted?.execution_id) navigate('/dashboard?tab=runs');
  };

  if (recipe.error) return <Alert severity="error">{recipe.error}</Alert>;
  if (!r) return <LinearProgress />;

  const model = r.model_graph_id ? (r.model_graph_name || r.model_graph_id) : r.model_name;
  const subtitle = [
    model ? `Model: ${model}${r.graph_revision ? ` rev ${r.graph_revision}` : ''}` : null,
    r.dataset_id ? `data: ${r.dataset_name || r.dataset_id}${r.dataset_version ? ` ${r.dataset_version}` : ''}` : null,
    r.edits_since_last_run ? `${r.edits_since_last_run} edit${r.edits_since_last_run === 1 ? '' : 's'} since last run` : null,
  ].filter(Boolean).join(' · ');

  // Training is a stage like the others: a titled card that is always the first of the list.
  const training = (
    <StageCard title="Training" note="how the model learns">
        {view === 'form' ? (
          <>
            {form.error && <Alert severity="warning">{form.error}</Alert>}
            {form.data && (
              <RecipeForm sections={form.data} settings={settings} onChange={setEdits} lrSchedule={estimate.data?.lr_schedule} columns={columns} />
            )}
          </>
        ) : (
          <Box sx={{ border: 1, borderColor: 'divider', borderRadius: '10px', p: '12px 14px' }}>
            <InputBase
              multiline fullWidth minRows={18} value={yamlEdit ?? r.yaml} onChange={(e) => setYamlEdit(e.target.value)}
              inputProps={{ 'aria-label': 'Recipe YAML', spellCheck: false }}
              sx={{ fontFamily: MONO_STACK, fontSize: 11, lineHeight: 1.55 }}
            />
            <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>Saving from here sends the YAML; the backend validates it against the training settings.</Typography>
          </Box>
        )}
    </StageCard>
  );

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5, mt: '-4px', mx: '-2px', lineHeight: 'normal' }}>
      <PageHeading title={`Recipe: ${r.name}`} subtitle={subtitle}>
        {revisionChoices(r).length > 1 && (
          <Box component="select" aria-label="Revision" value={String(r.revision)} onChange={(e) => openRevision(e.target.value)}
               sx={{ height: 30, fontSize: 12, borderRadius: '6px', px: '6px' }}>
            {revisionChoices(r).map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
          </Box>
        )}
        <SegmentedControl variant="pill" ariaLabel="View" value={view} onChange={setView} options={VIEWS} />
        {past ? (
          <Can action="write" what="restore a recipe revision"><Button variant="outlined" disabled={action.busy} onClick={restore}>Restore this revision</Button></Can>
        ) : (
          <>
            <Can action="write" what="save a recipe"><Button variant="outlined" disabled={action.busy} onClick={save}>Save</Button></Can>
            <Can action="write" what="run a recipe"><Button variant="contained" disabled={action.busy} onClick={run} sx={{ px: '14px' }}>Run ▸</Button></Can>
          </>
        )}
      </PageHeading>
      {past && (
        <Alert severity="info" action={<Button size="small" onClick={() => openRevision(null)}>Open the latest</Button>}>
          {`Revision ${r.revision} of ${r.current_revision}, read only. Restore it to make it the newest revision.`}
        </Alert>
      )}
      <UsedByPipelines recipeId={recipeId} />
      <ActionNotice notice={action.notice} onClose={action.clear} />

      <Box component="fieldset" disabled={past} sx={{ border: 0, p: 0, m: 0, minWidth: 0, display: 'flex', flexDirection: 'column', gap: 1.5 }}>
      <RecipeStagesPanel stages={stages} onChange={setStageEdits} columns={columns} unused={unusedStages} lead={training} />
      </Box>
      {!past && <RecipeCheckPanel recipeId={recipeId} onChanged={recipe.reload} onReport={setUnusedStages} />}
      <EstimatePanel
        estimate={estimate.data}
        loading={estimate.loading}
        error={estimate.error}
        onApply={past ? undefined : (patch) => { setEdits({ ...settings, ...patch }); setView('form'); }}
      />
    </Box>
  );
}
