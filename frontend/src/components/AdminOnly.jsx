// A screen for platform admins only (Compute, Settings). Anyone else who opens its address sees why instead of a
// screen whose every call the server refuses. While the permissions load, the screen is shown: the server decides.
import { Alert, Box } from '@mui/material';
import usePermissions from '../hooks/usePermissions.js';

export default function AdminOnly({ what, children }) {
  const { can, reason } = usePermissions();
  if (can('admin', true)) return children;
  return (
    <Box sx={{ p: 2 }}>
      <Alert severity="info">{reason('admin', `open ${what}`, true)}</Alert>
    </Box>
  );
}
