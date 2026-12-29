// The recipe checked against a saved pipeline (D22 §4.4): what fits, what does not, and one action to drop the
// settings the training stage no longer accepts. A check reports; only the button changes the recipe.
import { useEffect, useState } from 'react';
import { Alert, Box, Button, Typography } from '@mui/material';
import useApiData from '../../hooks/useApiData';
import SelectBox from '../../components/ui/SelectBox';
import Can from '../../components/ui/Can.jsx';
import { checkRecipe, listSavedPipelines, tidyRecipe } from './api';

export default function RecipeCheckPanel({ recipeId, onChanged, onReport }) {
  const pipelines = useApiData(listSavedPipelines, 'recipe-check-pipelines');
  const [pipelineId, setPipelineId] = useState('');
  const [version, setVersion] = useState(0);
  const [notice, setNotice] = useState(null);
  const report = useApiData(() => (pipelineId ? checkRecipe(recipeId, pipelineId) : null), `recipe-check|${recipeId}|${pipelineId}|${version}`);
  const list = Array.isArray(pipelines.data) ? pipelines.data : [];
  const r = report.data;
  const stageGone = Object.entries(r?.orphaned_stage_settings || {});
  // The stage entries the checked pipeline has no step for are shown as unused where they are edited.
  useEffect(() => { onReport?.(r ? r.unused_stages || [] : []); }, [r, onReport]);

  const tidy = async () => {
    try {
      const saved = await tidyRecipe(recipeId);
      setNotice({ severity: 'success', text: `Saved as revision ${saved.revision} without the unsupported settings.` });
      setVersion((v) => v + 1);
      onChanged?.();
    } catch (err) {
      setNotice({ severity: 'error', text: err?.message || 'Could not update the recipe.' });
    }
  };

  if (!list.length) return null;
  return (
    <Box sx={{ border: 1, borderColor: 'divider', borderRadius: '10px', p: '12px 14px', display: 'flex', flexDirection: 'column', gap: 1 }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <Typography sx={{ fontSize: 13, fontWeight: 600 }}>Check against a pipeline</Typography>
        <SelectBox value={pipelineId} onChange={(e) => { setPipelineId(e.target.value); setNotice(null); }} aria-label="Pipeline to check against">
          <option value="">Choose a saved pipeline…</option>
          {list.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
        </SelectBox>
      </Box>
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}
      {report.error && <Alert severity="error">{report.error}</Alert>}
      {r && (
        <Alert severity={r.ok ? 'success' : 'warning'}>
          {r.ok ? `Used by ${r.steps_using_recipe.map((s) => s.name || s.node).join(', ')}; nothing to fix.` : 'This recipe does not fully fit the pipeline:'}
          {r.problems.map((p) => <Box key={`${p.node}|${p.problem}`} sx={{ fontSize: 12 }}>{p.name || p.node ? `${p.name || p.node}: ` : ''}{p.problem}</Box>)}
          {r.orphaned_settings.length > 0 && (
            <Box sx={{ fontSize: 12 }}>The training stage no longer accepts: {r.orphaned_settings.join(', ')}.</Box>
          )}
          {stageGone.map(([stage, keys]) => <Box key={stage} sx={{ fontSize: 12 }}>The {stage} stage no longer accepts: {keys.join(', ')}.</Box>)}
          {r.invalid_settings && <Box sx={{ fontSize: 12 }}>{r.invalid_settings}</Box>}
        </Alert>
      )}
      {r && (r.unused_stages?.length > 0 || r.uncovered_steps?.length > 0) && (
        <Alert severity="info">
          {r.unused_stages.length > 0 && <Box sx={{ fontSize: 12 }}>Settings kept but unused by this pipeline (it has no such step): {r.unused_stages.join(', ')}.</Box>}
          {r.uncovered_steps.length > 0 && (
            <Box sx={{ fontSize: 12 }}>
              Steps this recipe holds no settings for, so they run on their own settings: {r.uncovered_steps.map((s) => s.name || s.node).join(', ')}.
            </Box>
          )}
        </Alert>
      )}
      {(r?.orphaned_settings.length > 0 || stageGone.length > 0) && (
        <Can action="write" what="update a recipe">
          <Button variant="outlined" size="small" sx={{ alignSelf: 'flex-start' }} onClick={tidy}>Remove unsupported settings</Button>
        </Can>
      )}
    </Box>
  );
}
