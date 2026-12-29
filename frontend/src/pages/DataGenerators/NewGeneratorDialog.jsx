// New generator (D25 §9.4): pick a modality, then a kind of it, then a name. Kinds and their default documents come
// from GET /data-generators/kinds; a kind that is not built yet shows its note and cannot be picked.
import { useState } from 'react';
import { Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, TextField } from '@mui/material';
import { ChoiceCard, Stepper } from '../../components/ui';
import { errorText } from '../../utils/plannedAction';
import { createGenerator } from './api';
import { modalitiesOf } from './generatorDocument';

const STEPS = ['Modality', 'Kind', 'Name'];

export default function NewGeneratorDialog({ kinds, existingNames, onCreated, onClose }) {
  const modalities = modalitiesOf(kinds);
  const [step, setStep] = useState(0);
  const [modality, setModality] = useState(modalities.find((m) => m.available)?.id || null);
  const [kindId, setKindId] = useState(null);
  const [name, setName] = useState('');
  const [state, setState] = useState({ busy: false, error: null });
  const kind = kinds.find((k) => k.id === kindId);
  const choices = modalities.find((m) => m.id === modality)?.kinds || [];

  const next = () => {
    if (step === 0) {
      setKindId((cur) => (choices.some((k) => k.id === cur && k.available) ? cur : choices.find((k) => k.available)?.id || null));
    }
    if (step === 1 && kind && !name) {
      let n = 1;
      while ((existingNames || []).includes(`${kind.id.split('.').pop()}-${n}`)) n += 1;
      setName(`${kind.id.split('.').pop()}-${n}`);
    }
    setStep(step + 1);
  };
  const create = async () => {
    setState({ busy: true, error: null });
    try {
      onCreated(await createGenerator(name.trim(), kind.default_document));
    } catch (e) {
      setState({ busy: false, error: errorText(e) });
    }
  };
  const canNext = (step === 0 && modality) || (step === 1 && kind?.available);

  return (
    <Dialog open onClose={onClose} fullWidth maxWidth="sm" aria-labelledby="new-generator-title">
      <DialogTitle id="new-generator-title">New data generator</DialogTitle>
      <DialogContent sx={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
        <Stepper steps={STEPS} active={step} />
        {step === 0 && (
          <Box role="radiogroup" aria-label="Modality" sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
            {modalities.map((m) => (
              <ChoiceCard key={m.id} title={m.label} selected={modality === m.id} disabled={!m.available}
                description={m.kinds.map((k) => k.name).join(' · ')} tag={m.available ? null : m.kinds[0]?.disabled_note || 'Coming soon'}
                onSelect={() => setModality(m.id)} />
            ))}
          </Box>
        )}
        {step === 1 && (
          <Box role="radiogroup" aria-label="Kind" sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
            {choices.map((k) => (
              <ChoiceCard key={k.id} title={k.name} description={k.description} selected={kindId === k.id} disabled={!k.available}
                tag={k.available ? null : k.disabled_note || 'Coming soon'} onSelect={() => setKindId(k.id)} />
            ))}
          </Box>
        )}
        {step === 2 && (
          <TextField autoFocus size="small" label="Name" value={name} onChange={(e) => setName(e.target.value)}
            helperText={`A ${kind?.name.toLowerCase()} generator; a run writes a dataset of this name unless you change it`}
            slotProps={{ htmlInput: { maxLength: 120 } }} />
        )}
        {state.error && <Alert severity="error">{state.error}</Alert>}
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Cancel</Button>
        {step > 0 && <Button onClick={() => setStep(step - 1)} disabled={state.busy}>Back</Button>}
        {step < 2
          ? <Button variant="contained" onClick={next} disabled={!canNext}>Next</Button>
          : <Button variant="contained" onClick={create} disabled={state.busy || !name.trim()}>Create</Button>}
      </DialogActions>
    </Dialog>
  );
}
