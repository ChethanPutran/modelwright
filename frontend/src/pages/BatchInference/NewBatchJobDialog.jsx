// "New batch job…": the batch_inference stage's fields from the stage catalog, started as a job right away.
import { useCallback, useState } from 'react';
import { Alert, Button, Dialog, DialogActions, DialogContent, DialogTitle, Typography } from '@mui/material';
import CatalogFieldForm from '../../components/ui/CatalogFieldForm';
import { catalogDefaults, jobFields, shownValues } from '../../components/ui/catalogFields';
import { useApiData } from '../../hooks/useApiData';
import { errorText } from '../../utils/plannedAction';
import { createBatchJob, getStageCatalog, listArtifacts } from './api';
import Can from '../../components/ui/Can.jsx';

function Form({ stage, artifacts, onCreated, onClose }) {
  const all = [...(stage.fields || []), ...(stage.advancedFields || [])];
  const [values, setValues] = useState(() => catalogDefaults(all));
  const fields = jobFields(all, values.model_path, artifacts);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const start = async () => {
    setBusy(true);
    try {
      const job = await createBatchJob(shownValues(fields, values));
      onCreated(job.job_id);
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <DialogContent dividers>
        {error && <Alert severity="error" sx={{ mb: 1.5 }}>{error}</Alert>}
        <CatalogFieldForm fields={fields} values={values} onChange={setValues} artifacts={artifacts} />
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Cancel</Button>
        <Can action="write" what="start a batch job"><Button variant="contained" disabled={busy || !values.model_path || !values.dataset_path} onClick={start}>Start</Button></Can>
      </DialogActions>
    </>
  );
}

export default function NewBatchJobDialog({ open, onClose, onCreated }) {
  const loader = useCallback(async () => {
    if (!open) return null;
    const [catalog, artifacts] = await Promise.all([getStageCatalog(), listArtifacts()]);
    const stages = catalog?.stages || catalog || [];
    return { stage: stages.find((s) => s.id === 'batch_inference'), artifacts: artifacts?.artifacts || [] };
  }, [open]);
  const { data, error } = useApiData(loader);
  return (
    <Dialog open={open} onClose={onClose} maxWidth="sm" fullWidth>
      <DialogTitle sx={{ fontSize: 15 }}>New batch job</DialogTitle>
      {error && <DialogContent><Alert severity="error">{error}</Alert></DialogContent>}
      {data && !data.stage && <DialogContent><Typography>The server has no batch inference stage.</Typography></DialogContent>}
      {data?.stage && <Form stage={data.stage} artifacts={data.artifacts} onCreated={onCreated} onClose={onClose} />}
    </Dialog>
  );
}
