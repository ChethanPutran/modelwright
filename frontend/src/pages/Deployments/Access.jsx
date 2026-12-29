// A running deployment's limits, CORS and stored inputs (D26 §5, ISS-0552): the deployment stage's own fields from the
// stage catalog, filled with the policy the server reports, saved with PATCH .../policy and pushed to the replicas.
import { useCallback, useState } from 'react';
import { Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, Typography } from '@mui/material';
import CatalogFieldForm from '../../components/ui/CatalogFieldForm.jsx';
import Can from '../../components/ui/Can.jsx';
import { useApiData } from '../../hooks/useApiData';
import { errorText } from '../../utils/plannedAction';
import { getStageCatalog, updatePolicy } from './api';
import { policyChanges, policyFields, policyFieldShown, policyValues } from './policy';

function AccessBody({ deploymentId, policy, onSaved }) {
  const { data: catalog, error } = useApiData(useCallback(() => getStageCatalog(), []));
  const [values, setValues] = useState(() => policyValues(policy));
  const [result, setResult] = useState(null);
  const [problem, setProblem] = useState(null);
  const fields = policyFields(catalog, policy).filter((f) => policyFieldShown(f, values));
  const changes = policyChanges(policy, values);

  const save = async () => {
    setProblem(null);
    try {
      const answer = await updatePolicy(deploymentId, changes);
      setResult(answer);
      setValues(policyValues(answer.policy));
      onSaved();
    } catch (err) {
      setProblem(errorText(err));
    }
  };

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5 }}>
      {(error || problem) && <Alert severity="error">{problem || error}</Alert>}
      {result && (
        <Alert severity={result.problem ? 'warning' : 'success'} onClose={() => setResult(null)}>
          {result.problem
            ? `Saved. The replicas were not told (${result.problem}); they get the settings when they next start.`
            : `Saved and applied to ${result.applied_to.length} replica${result.applied_to.length === 1 ? '' : 's'}.`}
        </Alert>
      )}
      <Typography variant="body2" sx={{
        color: "text.secondary"
      }}>
        The replicas apply these at once, without deploying again. Limits count per replica.
      </Typography>
      <CatalogFieldForm fields={fields} values={values} onChange={setValues} />
      <Can action="deploy" what="change the serving settings">
        <Box>
          <Button variant="contained" disabled={!Object.keys(changes).length} onClick={save}>Save</Button>
        </Box>
      </Can>
    </Box>
  );
}

export default function Access({ deploymentId, policy, open, onClose, onSaved }) {
  return (
    <Dialog open={open} onClose={onClose} fullWidth maxWidth="sm">
      <DialogTitle>Access and limits</DialogTitle>
      <DialogContent>
        {open && policy && <AccessBody deploymentId={deploymentId} policy={policy} onSaved={onSaved} />}
      </DialogContent>
      <DialogActions><Button onClick={onClose}>Close</Button></DialogActions>
    </Dialog>
  );
}
