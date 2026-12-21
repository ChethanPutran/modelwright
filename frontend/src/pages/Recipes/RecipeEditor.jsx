// One training recipe (d21 "TrainingRecipe"): its settings as the backend's form (GET /recipes/{id}/form) or as YAML
// rendered by the backend, the estimate in the side pane, Save (a new revision) and Run.
import { useState } from 'react';
import { Alert, Box, Button, InputBase, LinearProgress, Typography } from '@mui/material';
import { useNavigate } from 'react-router-dom';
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
import RecipeStagesPanel from './RecipeStagesPanel';
import RecipeForm from './RecipeForm';
import Can from '../../components/ui/Can.jsx';

const VIEWS = [{ id: 'form', label: 'Form' }, { id: 'yaml', label: 'YAML' }];
const BINDINGS = ['name', 'model_graph_id', 'graph_revision', 'model_name', 'dataset_id', 'dataset_version'];

export default function RecipeEditor({ recipeId }) {
  const navigate = useNavigate();
  const recipe = useApiData(() => getRecipe(recipeId), `recipe|${recipeId}`);
  const form = useApiData(() => getRecipeForm(recipeId), `recipe-form|${recipeId}`);
  const r = recipe.data;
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
  // The estimate follows unsaved form values; null asks for the saved revision.
  const estimate = useApiData(() => estimateRecipe(recipeId, edits), `est|${recipeId}|${JSON.stringify(edits)}`);
  const action = usePlannedAction();

  const bindings = r ? Object.fromEntries(BINDINGS.map((k) => [k, r[k] ?? null])) : {};

  const save = async () => {
    const body = view === 'yaml' && yamlEdit !== null ? { ...bindings, settings: null, yaml: yamlEdit, stages } : { ...bindings, settings, yaml: null, stages };
    const saved = await action.run(() => saveRecipe(recipeId, body), (res) => `Saved as revision ${res.revision}.`);
    if (saved) { setEdits(null); setYamlEdit(null); setStageEdits(null); recipe.reload(); }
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

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5, mt: '-4px', mx: '-2px', lineHeight: 'normal' }}>
      <PageHeading title={`Recipe: ${r.name}`} subtitle={subtitle}>
        <SegmentedControl variant="pill" ariaLabel="View" value={view} onChange={setView} options={VIEWS} />
        <Can action="write" what="save a recipe"><Button variant="outlined" disabled={action.busy} onClick={save}>Save</Button></Can>
        <Can action="write" what="run a recipe"><Button variant="contained" disabled={action.busy} onClick={run} sx={{ px: '14px' }}>Run ▸</Button></Can>
      </PageHeading>
      <UsedByPipelines recipeId={recipeId} />
      <ActionNotice notice={action.notice} onClose={action.clear} />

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
      <RecipeStagesPanel stages={stages} onChange={setStageEdits} columns={columns} unused={unusedStages} />
      <RecipeCheckPanel recipeId={recipeId} onChanged={recipe.reload} onReport={setUnusedStages} />
      <EstimatePanel
        estimate={estimate.data}
        loading={estimate.loading}
        error={estimate.error}
        onApply={(patch) => { setEdits({ ...settings, ...patch }); setView('form'); }}
      />
    </Box>
  );
}
