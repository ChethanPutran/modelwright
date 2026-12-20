// The settings a recipe holds for stages other than training (D22 §4.1): one form per stage, from that stage's catalog
// fields. A step of that type that names this recipe takes these values at run start. `stages` is the edited map
// ({ stage: settings }); an entry added here is saved with the recipe.
import { useState } from 'react';
import { Box, Button, LinearProgress, NativeSelect, Typography } from '@mui/material';
import useApiData from '../../hooks/useApiData';
import Can from '../../components/ui/Can.jsx';
import { getStageForm, getStages } from './api';
import RecipeForm from './RecipeForm';

function StageForm({ stage, name, settings, onChange, onRemove }) {
  const form = useApiData(() => getStageForm(stage, settings), `stage-form|${stage}|${JSON.stringify(settings)}`);
  return (
    <Box sx={{ border: 1, borderColor: 'divider', borderRadius: '10px', p: '12px 14px', display: 'flex', flexDirection: 'column', gap: 1 }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <Typography sx={{ fontSize: 13, fontWeight: 600, flexGrow: 1 }}>{name}</Typography>
        <Can action="write" what="edit a recipe"><Button size="small" color="error" onClick={onRemove}>Remove</Button></Can>
      </Box>
      {!form.data && <LinearProgress />}
      {form.data && <RecipeForm sections={form.data} settings={settings} onChange={onChange} />}
    </Box>
  );
}

export default function RecipeStagesPanel({ stages, onChange }) {
  const catalog = useApiData(getStages, 'recipe-stages|catalog');
  const [adding, setAdding] = useState('');
  const all = Array.isArray(catalog.data?.stages) ? catalog.data.stages : [];
  const nameOf = (id) => all.find((s) => s.id === id)?.name || id;
  const held = Object.keys(stages);
  const choices = all.filter((s) => s.id !== 'training' && !held.includes(s.id));
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
      <Typography sx={{ fontSize: 13, fontWeight: 600 }}>Other stages</Typography>
      <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>
        A step of that type that names this recipe takes these settings when the pipeline runs.
      </Typography>
      {held.map((id) => (
        <StageForm key={id} stage={id} name={nameOf(id)} settings={stages[id]}
          onChange={(next) => onChange({ ...stages, [id]: next })}
          onRemove={() => onChange(Object.fromEntries(Object.entries(stages).filter(([k]) => k !== id)))} />
      ))}
      <Can action="write" what="edit a recipe">
        <Box sx={{ display: 'flex', gap: 1, alignItems: 'center' }}>
          <NativeSelect value={adding} onChange={(e) => setAdding(e.target.value)} inputProps={{ 'aria-label': 'Stage to add' }}>
            <option value="">Add settings for a stage…</option>
            {choices.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
          </NativeSelect>
          <Button size="small" variant="outlined" disabled={!adding} onClick={() => { onChange({ ...stages, [adding]: {} }); setAdding(''); }}>Add</Button>
        </Box>
      </Can>
    </Box>
  );
}
