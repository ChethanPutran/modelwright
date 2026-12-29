// The settings a recipe holds for stages other than training (D22 §4.1): one form per stage, from that stage's catalog
// fields. A step of that type that names this recipe takes these values at run start. `stages` is the edited map
// ({ stage: settings }); an entry added here is saved with the recipe.
import { useState } from 'react';
import { Box, Button, InputBase, LinearProgress, Typography } from '@mui/material';
import useApiData from '../../hooks/useApiData';
import SelectBox from '../../components/ui/SelectBox';
import Can from '../../components/ui/Can.jsx';
import { getStageForm, getStages } from './api';
import RecipeForm from './RecipeForm';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined } from '@mui/icons-material';

// A titled card of one stage's settings. Training has one too, so every stage reads the same; only the others can be removed.
export function StageCard({ title, note, onRemove, unused = false, children }) {
  return (
    <Box sx={{ border: 1, borderColor: 'divider', borderRadius: '10px', p: '12px 14px', display: 'flex', flexDirection: 'column', gap: 1, opacity: unused ? 0.6 : 1 }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <Typography sx={{ fontSize: 13, fontWeight: 600, flexGrow: 1 }}>
          {title}
          {note && <Typography component="span" sx={{ fontSize: 11, color: 'text.secondary', fontWeight: 400, ml: 1 }}>{note}</Typography>}
          {unused && <Typography component="span" sx={{ fontSize: 11, color: 'warning.main', ml: 1 }}>unused by the checked pipeline</Typography>}
        </Typography>
        {onRemove && <Can action="write" what="edit a recipe"><ActionButton icon={DeleteOutlineOutlined} label="Remove" color="error" onClick={onRemove}/></Can>}
      </Box>
      {children}
    </Box>
  );
}

function StageForm({ stage, name, settings, onChange, onRemove, columns, unused }) {
  const form = useApiData(() => getStageForm(stage, settings), `stage-form|${stage}|${JSON.stringify(settings)}`);
  // The form is asked for again after each edit (which fields apply depends on the values); keep showing the last
  // one meanwhile, so the controls do not vanish and lose focus while it loads.
  const [last, setLast] = useState(null);
  if (form.data && form.data !== last) setLast(form.data);
  const sections = form.data || last;
  return (
    <StageCard title={name} onRemove={onRemove} unused={unused}>
      {!sections && !form.error && <LinearProgress />}
      {form.error && !sections && <Typography sx={{ fontSize: 12, color: 'error.main' }}>{form.error}</Typography>}
      {sections && <RecipeForm sections={sections} settings={settings} onChange={onChange} columns={columns} />}
    </StageCard>
  );
}

// `lead` is the training stage's card: it is always the first stage of the list, below the row that adds the others.
export default function RecipeStagesPanel({ stages, onChange, columns, unused = [], lead = null }) {
  const catalog = useApiData(getStages, 'recipe-stages|catalog');
  const [adding, setAdding] = useState('');
  const [stepId, setStepId] = useState('');
  const all = Array.isArray(catalog.data?.stages) ? catalog.data.stages : [];
  // An entry is for a stage type ("preprocessing") or for one step of the pipeline ("preprocessing@prep2"), which wins.
  const nameOf = (key) => {
    const [id, step] = key.split('@');
    return `${all.find((s) => s.id === id)?.name || id}${step ? ` · step ${step}` : ' · every step of this type'}`;
  };
  const held = Object.keys(stages);
  const key = adding && (stepId.trim() ? `${adding}@${stepId.trim()}` : adding);
  const choices = all.filter((s) => s.id !== 'training');
  const adder = (
    <Can action="write" what="edit a recipe">
      <Box sx={{ display: 'flex', gap: 1, alignItems: 'center' }}>
        <SelectBox value={adding} onChange={(e) => setAdding(e.target.value)} aria-label="Stage to add">
          <option value="">Add settings for a stage…</option>
          {choices.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
        </SelectBox>
        <InputBase value={stepId} onChange={(e) => setStepId(e.target.value)} placeholder="step id (optional)" inputProps={{ 'aria-label': 'Step id' }}
          sx={{ fontSize: 12, border: 1, borderColor: 'line.frame', borderRadius: '5px', px: 1, height: 26 }} />
        <Button size="small" variant="outlined" disabled={!adding || held.includes(key)} onClick={() => { onChange({ [key]: {}, ...stages }); setAdding(''); setStepId(''); }}>Add</Button>
      </Box>
    </Can>
  );
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
      <Typography sx={{ fontSize: 13, fontWeight: 600 }}>Stages</Typography>
      <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>
        Training is always part of a recipe. A step of another type that names this recipe takes that stage's settings when the pipeline runs. Give a step id to set one step only; it wins over the entry for the whole type.
      </Typography>
      {adder}
      {lead}
      {held.map((id) => (
        <StageForm key={id} stage={id} name={nameOf(id)} settings={stages[id]} columns={columns} unused={unused.includes(id)}
          onChange={(next) => onChange({ ...stages, [id]: next })}
          onRemove={() => onChange(Object.fromEntries(Object.entries(stages).filter(([k]) => k !== id)))} />
      ))}
    </Box>
  );
}
