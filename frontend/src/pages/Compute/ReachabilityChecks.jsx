// Results of a reachability check (D23 §6.5): from the platform on demand, or what a node's agent saw when it started.
import { Alert } from '@mui/material';

export default function ReachabilityChecks({ checks }) {
  return checks.map((c) => (
    <Alert key={c.name} severity={c.ok ? 'success' : c.warning ? 'warning' : 'error'} sx={{ py: 0, mb: 0.5, fontSize: 12 }}>
      {c.detail}
    </Alert>
  ));
}
