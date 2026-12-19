// The "New …" dialog of a list screen: the fields the backend describes (GET /<area>/forms/create, FormField), drawn
// by SchemaFields, with selects of the project's objects (`source`) filled from their list endpoints.
// `loadForm()` returns the form; `onSubmit(body)` posts the nested body and resolves the created object, which
// `onDone(created)` receives. `prepare(body, fields)` may adjust the body first (e.g. labels the request needs).
// Render it only while open: it loads the form when it mounts.
import { useEffect, useState } from 'react';
import { Alert, Button, Dialog, DialogActions, DialogContent, DialogTitle, LinearProgress } from '@mui/material';
import SchemaFields from './SchemaFields';
import { initialValues, missingRequired, toBody } from './formValues';
import { loadFormSources } from '../../services/formSources';
import { errorText } from '../../utils/plannedAction';

export default function FormDialog({ title, submitLabel = 'Create', loadForm, onSubmit, onDone, onClose, prepare, initial }) {
  const [form, setForm] = useState({ fields: null, sources: {}, error: null });
  const [values, setValues] = useState({});
  const [state, setState] = useState({ busy: false, error: null });

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const { fields } = await loadForm();
        const sources = await loadFormSources(fields);
        if (cancelled) return;
        setForm({ fields, sources, error: null });
        setValues({ ...initialValues(fields), ...(initial || {}) });
      } catch (err) {
        if (!cancelled) setForm({ fields: [], sources: {}, error: errorText(err) });
      }
    })();
    return () => { cancelled = true; };
  }, [loadForm, initial]);

  const fields = form.fields || [];
  const missing = missingRequired(fields, values);
  const optionsFor = (field) => (field.source ? form.sources[field.source] || [] : null);
  const submit = async () => {
    setState({ busy: true, error: null });
    try {
      const body = toBody(fields, values);
      const created = await onSubmit(prepare ? prepare(body, fields) : body);
      onDone?.(created);
    } catch (err) {
      setState({ busy: false, error: errorText(err) });
    }
  };

  return (
    <Dialog open onClose={onClose} maxWidth={fields.some((f) => f.type === 'rows') ? 'md' : 'sm'} fullWidth aria-labelledby="form-dialog-title">
      <DialogTitle id="form-dialog-title" sx={{ fontSize: 15 }}>{title}</DialogTitle>
      <DialogContent sx={{ pt: '8px !important' }}>
        {!form.fields && !form.error && <LinearProgress />}
        {form.error && <Alert severity="error">{form.error}</Alert>}
        <SchemaFields fields={fields} values={values} onChange={setValues} optionsFor={optionsFor} disabled={state.busy} />
        {state.error && <Alert severity="error" sx={{ mt: 2 }}>{state.error}</Alert>}
      </DialogContent>
      <DialogActions>
        <Button variant="outlined" onClick={onClose}>Cancel</Button>
        <Button variant="contained" onClick={submit} disabled={state.busy || !form.fields || missing.length > 0}
          title={missing.length ? `Fill in: ${missing.join(', ')}` : undefined}>
          {submitLabel}
        </Button>
      </DialogActions>
    </Dialog>
  );
}
