// The saved pipeline's repeats (D29 §11): groups of steps that run in rounds until a condition holds. The form is the
// one the backend describes (GET /pipelines/stages `repeat`), filled with the steps on the canvas.
import { useState } from 'react';
import { Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, Typography } from '@mui/material';
import CatalogFieldForm from '../../../../components/ui/CatalogFieldForm.jsx';
import { smallButtonSx } from '../../../../components/ui';
import { REPEAT_FIELDS } from '../../../../constants/pipelineStages';
import { formFromRepeat, newRepeatId, repeatFromForm, repeatProblem } from './repeats';

export default function RepeatDialog({ repeats, nodes, conditions, onChange, onClose }) {
  const [editing, setEditing] = useState(null); // { id, previous, values } while one is being written

  const choices = { steps: nodes.map((n) => ({ value: n.id, label: n.name || n.id })) };
  const fields = REPEAT_FIELDS.map((f) => {
    if (f.source === 'conditions') return { ...f, suggestions: conditions };
    if (f.source !== 'steps') return f;
    const options = f.allowEmpty ? [{ value: '', label: 'Nothing' }, ...choices.steps] : choices.steps;
    return { ...f, options };
  });

  const edit = (previous) => setEditing({
    id: previous?.id || newRepeatId(repeats, nodes), previous, values: formFromRepeat(REPEAT_FIELDS, previous),
  });
  const keep = () => {
    const next = repeatFromForm(editing.values, editing.id, editing.previous);
    onChange(editing.previous ? repeats.map((r) => (r.id === next.id ? next : r)) : [...repeats, next]);
    setEditing(null);
  };
  const problem = editing ? repeatProblem(editing.values) : null;

  return (
    <Dialog open onClose={onClose} maxWidth="sm" fullWidth aria-labelledby="repeat-title">
      <DialogTitle id="repeat-title" sx={{ fontSize: 15 }}>Repeat steps</DialogTitle>
      <DialogContent sx={{ pt: '8px !important' }}>
        {editing ? (
          <CatalogFieldForm fields={fields} values={editing.values} onChange={(values) => setEditing({ ...editing, values })} />
        ) : (
          <>
            {!repeats.length && (
              <Typography variant="body2" sx={{ color: 'text.secondary' }}>
                No step repeats. A repeat runs a group of steps in rounds, such as training and evaluation, until the
                result is good enough.
              </Typography>
            )}
            {repeats.map((r) => (
              <Box key={r.id} sx={{ display: 'flex', alignItems: 'center', gap: 1, py: 0.75 }}>
                <Box sx={{ flexGrow: 1, minWidth: 0 }}>
                  <Typography variant="body2" sx={{ fontWeight: 600 }}>{r.name}</Typography>
                  <Typography variant="caption" sx={{ color: 'text.secondary' }}>
                    {`${r.steps.map((id) => nodes.find((n) => n.id === id)?.name || id).join(', ')} · until ${r.until} · at most ${r.max_rounds} rounds`}
                  </Typography>
                </Box>
                <Button size="small" variant="outlined" sx={smallButtonSx} aria-label={`Edit ${r.name}`} onClick={() => edit(r)}>Edit</Button>
                <Button size="small" variant="outlined" color="error" sx={smallButtonSx} aria-label={`Remove ${r.name}`}
                  onClick={() => onChange(repeats.filter((other) => other.id !== r.id))}>Remove</Button>
              </Box>
            ))}
          </>
        )}
        {problem && <Alert severity="info" sx={{ mt: 2 }}>{problem}</Alert>}
      </DialogContent>
      <DialogActions>
        {editing ? (
          <>
            <Button variant="outlined" onClick={() => setEditing(null)}>Back</Button>
            <Button variant="contained" onClick={keep} disabled={Boolean(problem)}>Done</Button>
          </>
        ) : (
          <>
            <Button variant="outlined" onClick={onClose}>Close</Button>
            <Button variant="contained" onClick={() => edit(null)}>Add repeat</Button>
          </>
        )}
      </DialogActions>
    </Dialog>
  );
}
